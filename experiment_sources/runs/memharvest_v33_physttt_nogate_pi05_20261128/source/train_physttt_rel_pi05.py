"""Train nogate on bjh800-3-2 (3x H800)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
from pathlib import Path
import shutil
import time

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from openpi.models import tokenizer
from openpi.shared import array_typing, normalize
from openpi.training import optimizer, sharding
import optax
import orbax.checkpoint as ocp

from phys_ttt_pi0 import (
    PHYSICAL_DIM,
    PHYSTTT_FEAT_DIM,
    TTT_FAST_DIM,
    PhysTTTPi0Config,
    encode_physttt_state,
)

PROMPTS = {
    'S': 'pick the fruit, place it in the basket, and return to the rest pose.',
    'R': 'open the gripper and return to the rest pose.',
}
ACTION_HORIZON = 20
ACTION_DIM = 32
TOKEN_LENGTH = 64
BATCH_SIZE = 64
MIX = {'D': 32, 'S': 23, 'R': 9}


def atomic_json(path, payload):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    temp.replace(path)


class Batches:
    def __init__(
        self,
        prepared: Path,
        records: list[dict],
        physttt_anchors: dict,
        geo_stats: dict,
        *,
        center_jitter_m: float = 0.005,
        radius_jitter_m: float = 0.002,
        arm_occlusion_prob: float = 0.30,
        neighbor_drop_prob: float = 0.10,
    ):
        self.prepared = prepared
        self.records = records
        self.physttt_anchors = physttt_anchors
        self.geo_stats = geo_stats
        self.center_jitter_m = float(center_jitter_m)
        self.radius_jitter_m = float(radius_jitter_m)
        self.arm_occlusion_prob = float(arm_occlusion_prob)
        self.neighbor_drop_prob = float(neighbor_drop_prob)
        self.encoder = tokenizer.PaligemmaTokenizer(TOKEN_LENGTH)
        self.motion = []
        self.groups = {}
        for record in records:
            path = self.prepared / (record['episode'] + '.motion.npy')
            motion = np.load(path, allow_pickle=False)
            if motion.dtype != np.float32 or motion.shape != (record['frames'], 2, PHYSICAL_DIM):
                raise ValueError(f'Invalid prepared motion sequence {path}')
            self.motion.append(motion)
        for kind in MIX:
            ids = [index for index, record in enumerate(records) if record['sampling_group'] == kind]
            cumulative = np.cumsum([len(self.motion[index]) for index in ids])
            if not len(ids) or cumulative[-1] <= 0:
                raise ValueError(f'Empty sampling group {kind}')
            self.groups[kind] = np.asarray(ids), cumulative

        values = np.concatenate(self.motion, axis=0)
        names = ('state', 'actions')
        q01, q99 = np.quantile(values, [.01, .99], axis=0).astype(np.float32)
        if q01.shape != (2, PHYSICAL_DIM) or not np.isfinite([q01, q99]).all() or not (q99 > q01).all():
            raise ValueError('Invalid recomputed normalization statistics')
        self.stats = {
            name: normalize.NormStats(
                mean=values[:, i].mean(axis=0),
                std=values[:, i].std(axis=0),
                q01=q01[i],
                q99=q99[i],
            )
            for i, name in enumerate(names)
        }
        self.options = (q01, q99 - q01 + 1e-6)
        self.frame_workers = ThreadPoolExecutor(max_workers=8)

    def read_frame(self, pair):
        index, frame = pair
        record = self.records[index]
        path = self.prepared / (record['episode'] + '.rgb.npy')
        images = np.load(path, mmap_mode='r', allow_pickle=False)
        if images.dtype != np.uint8 or images.shape != (record['frames'], 2, 256, 256, 3):
            raise ValueError(f'Invalid prepared view sequence {path}')
        return np.asarray(images[frame], dtype=np.float32) / 127.5 - 1.0

    def sample_pairs(self, step, micro_batch, seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
        pairs = []
        for kind, n in MIX.items():
            ids, cumulative = self.groups[kind]
            frames = rng.integers(0, cumulative[-1], size=n)
            loc = np.searchsorted(cumulative, frames, side='right')
            offsets = np.r_[0, cumulative[:-1]]
            pairs.extend(zip(ids[loc], frames - offsets[loc], strict=True))
        rng.shuffle(pairs)
        padded_size = math.ceil(BATCH_SIZE / micro_batch) * micro_batch
        pairs.extend(pairs[:padded_size - BATCH_SIZE])
        return pairs

    def _apply_arm_occlusion(self, env_img: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
        """Asymmetric cutout on fixed environment view only; returns (img, is_occluded)."""
        if self.arm_occlusion_prob <= 0.0 or rng.random() >= self.arm_occlusion_prob:
            return env_img, False
        img = env_img.copy()
        h = int(rng.integers(32, 65))
        w = int(rng.integers(32, 65))
        y0 = int(rng.integers(32, 224 - h + 1))
        x0 = int(rng.integers(0, 256 - w + 1))
        fill = rng.uniform(-0.6, 0.2, size=(1, 1, 3)).astype(np.float32)
        img[y0:y0 + h, x0:x0 + w, :] = fill
        return img, True

    def batch(self, step, micro_batch, seed, *, augment: bool = True):
        pairs = self.sample_pairs(step, micro_batch, seed)
        aug_rng = np.random.default_rng(np.random.SeedSequence([seed + 9973, step])) if augment else None
        padded_size = len(pairs)
        frames = np.stack(list(self.frame_workers.map(self.read_frame, pairs)), axis=0)
        valid = np.ones(padded_size, dtype=bool)
        state = np.zeros((padded_size, ACTION_DIM), dtype=np.float32)
        actions = np.zeros((padded_size, ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
        tokens, masks = [], []
        q01, scale = self.options
        for i, (index, frame) in enumerate(pairs):
            record = self.records[index]
            motion = self.motion[index]
            tail = np.minimum(frame + np.arange(ACTION_HORIZON), len(motion) - 1)
            raw_s = motion[frame, 0]
            prev_raw_s = motion[max(0, frame - 1), 0]
            s = 2.0 * (raw_s - q01[0]) / scale[0] - 1.0
            a = 2.0 * (motion[tail, 1] - q01[1]) / scale[1] - 1.0

            is_occ = False
            if aug_rng is not None and record['kind'] == 'S':
                frames[i, 0], is_occ = self._apply_arm_occlusion(frames[i, 0], aug_rng)

            info = self.physttt_anchors[record['episode']]
            state[i] = encode_physttt_state(
                s,
                raw_s,
                prev_raw_s,
                info['center_m'],
                info['radius_m'],
                info.get('neighbors', []),
                record['kind'],
                self.geo_stats,
                is_occluded=is_occ,
                rng=aug_rng,
                center_jitter_m=self.center_jitter_m if augment else 0.0,
                radius_jitter_m=self.radius_jitter_m if augment else 0.0,
                neighbor_drop_prob=self.neighbor_drop_prob if augment else 0.0,
            )
            actions[i, :, :PHYSICAL_DIM] = a
            token, mask = self.encoder.tokenize(PROMPTS[record['kind']], s)
            if mask.all():
                raise ValueError('Fixed prompt and 8 state values do not fit the token budget')
            tokens.append(token.astype(np.int32))
            masks.append(mask)
        grouped = (padded_size // micro_batch, micro_batch)

        def reshape(array):
            return np.ascontiguousarray(array).reshape(*grouped, *array.shape[1:])

        return model_api.Observation(
            images={'base_0_rgb': reshape(frames[:, 0]), 'left_wrist_0_rgb': reshape(frames[:, 1])},
            image_masks={'base_0_rgb': reshape(valid), 'left_wrist_0_rgb': reshape(valid)},
            state=reshape(state),
            tokenized_prompt=reshape(np.stack(tokens)),
            tokenized_prompt_mask=reshape(np.stack(masks)),
        ), reshape(actions), reshape(np.arange(padded_size) < BATCH_SIZE)


def initialize(base: Path, mesh, rng, schedule, config: PhysTTTPi0Config):
    model = nnx.eval_shape(lambda: config.create(rng))
    graph, expected = nnx.split(model, nnx.Param)
    ref_dict = expected.to_pure_dict()
    adarms_w = int(ref_dict['action_in_proj']['kernel'].shape[-1])
    llm_w = 2048
    np_rng = np.random.default_rng(20261127)

    def lecun(in_d, out_d, bias=True):
        d = {'kernel': (np_rng.standard_normal((in_d, out_d)) / np.sqrt(in_d)).astype(np.float32)}
        if bias:
            d['bias'] = np.zeros((out_d,), dtype=np.float32)
        return d

    def zeros(in_d, out_d):
        return {
            'kernel': np.zeros((in_d, out_d), dtype=np.float32),
            'bias': np.zeros((out_d,), dtype=np.float32),
        }

    concrete_adapter = {}
    if config.use_physttt:
        concrete_adapter['rel_enc'] = lecun(PHYSTTT_FEAT_DIM, TTT_FAST_DIM)
        concrete_adapter['ttt_q'] = lecun(TTT_FAST_DIM, TTT_FAST_DIM)
        concrete_adapter['ttt_k'] = lecun(TTT_FAST_DIM, TTT_FAST_DIM)
        concrete_adapter['ttt_v'] = lecun(TTT_FAST_DIM, TTT_FAST_DIM)
        concrete_adapter['ttt_w0'] = lecun(TTT_FAST_DIM, TTT_FAST_DIM, bias=True)
        concrete_adapter['ttt_phase_proj'] = lecun(TTT_FAST_DIM, TTT_FAST_DIM)
        concrete_adapter['ttt_out_adarms'] = zeros(TTT_FAST_DIM * 2, adarms_w)
    if config.use_rel_prefix:
        concrete_adapter['rel_prefix_in'] = lecun(PHYSTTT_FEAT_DIM, TTT_FAST_DIM)
        concrete_adapter['rel_prefix_out'] = zeros(TTT_FAST_DIM, 2 * llm_w)

    loaded = model_api.restore_params(base / 'params', restore_type=np.ndarray)
    if isinstance(loaded, dict) and set(loaded) == {'params'}:
        loaded = loaded['params']
    base_ref = {k: v for k, v in ref_dict.items() if k not in concrete_adapter}
    array_typing.check_pytree_equality(expected=base_ref, got=loaded, check_shapes=True, check_dtypes=False)
    merged = {}
    for k, ref_v in ref_dict.items():
        src_v = concrete_adapter[k] if k in concrete_adapter else loaded[k]
        merged[k] = jax.tree.map(lambda shape, value: np.asarray(value, dtype=shape.dtype), ref_v, src_v)
    physttt_keys = ('rel_enc', 'ttt_q', 'ttt_k', 'ttt_v', 'ttt_w0', 'ttt_phase_proj', 'ttt_out_adarms')
    physttt_count = sum(x.size for k in physttt_keys for x in jax.tree.leaves(merged.get(k, {})))
    prefix_count = sum(x.size for k in ('rel_prefix_in', 'rel_prefix_out') for x in jax.tree.leaves(merged.get(k, {})))
    logging.info('Adapter parameters: PhysTTT=%d RelPrefix=%d', physttt_count, prefix_count)
    expected.replace_by_pure_dict(merged)
    parameter_sharding = sharding.fsdp_sharding(expected, mesh)
    params = jax.device_put(expected, parameter_sharding)
    tx = optimizer.create_optimizer(optimizer.AdamW(), schedule)
    opt_shape = jax.eval_shape(tx.init, params)
    opt_sharding = sharding.fsdp_sharding(opt_shape, mesh)
    opt_state = jax.jit(tx.init, in_shardings=(parameter_sharding,), out_shardings=opt_sharding)(params)
    logging.info(
        'Loaded pi05_base %s + PhysTTT=%s RelPrefix=%s PH-FM=%s, %s trainable parameters',
        base, config.use_physttt, config.use_rel_prefix, config.use_ph_fm,
        f'{sum(x.size for x in jax.tree.leaves(params)):,}',
    )
    return graph, params, parameter_sharding, opt_state, opt_sharding, tx


def update_function(graph, tx, micro_count, padded):
    def loss(model, rng, batch):
        observation, actions, valid = batch
        errors = model.compute_loss(rng, observation, actions, train=True)
        if padded:
            return jnp.sum(jnp.where(valid, jnp.mean(errors, axis=-1), 0.0)) / BATCH_SIZE
        return jnp.mean(errors)

    loss_and_gradient = nnx.value_and_grad(loss)

    def step(params, opt_state, ema, rng, batches):
        def accumulate(total, inputs):
            key, batch = inputs
            loss_value, grads = loss_and_gradient(nnx.merge(graph, params), key, batch)
            return jax.tree.map(jnp.add, total, grads), loss_value

        zero = jax.tree.map(jnp.zeros_like, params)
        grad_sum, losses = jax.lax.scan(accumulate, zero, (jax.random.split(rng, micro_count), batches))
        grads = grad_sum if padded else jax.tree.map(lambda value: value / micro_count, grad_sum)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        ema = jax.tree.map(lambda average, current: 0.999 * average + 0.001 * current, ema, params)
        return params, opt_state, ema, jnp.sum(losses) if padded else jnp.mean(losses), optax.global_norm(grads)

    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--physttt-anchors', type=Path, required=True)
    parser.add_argument('--geo-stats', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--micro-batch', type=int, default=32)
    parser.add_argument('--seed', type=int, default=20261127)
    parser.add_argument('--first-checkpoint', type=int, default=100)
    parser.add_argument('--checkpoint-interval', type=int, default=1000)
    parser.add_argument('--compilation-cache', type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'assets').mkdir(parents=True, exist_ok=True)
    devices = jax.device_count()
    if devices != 3 or not 0 < args.micro_batch <= BATCH_SIZE or args.micro_batch % devices:
        raise RuntimeError('Expected 3 GPUs and a divisible micro-batch')

    verified = json.loads((args.prepared / 'validated.json').read_text())
    records = verified['records']
    if len({item['episode'] for item in records}) != 4450:
        raise ValueError('The mixture must contain 4450 unique episode IDs')
    physttt_anchors = json.loads(args.physttt_anchors.read_text())
    geo_stats = json.loads(args.geo_stats.read_text())

    jax.config.update('jax_compilation_cache_dir', str(args.compilation_cache or args.out.parent / 'jax_cache'))
    logging.info('JAX devices: %s', jax.devices())
    dataset = Batches(args.prepared, records, physttt_anchors, geo_stats)
    normalize.save(args.out / 'assets', dataset.stats)
    if args.geo_stats.resolve() != (args.out / 'assets/geo_stats.json').resolve():
        shutil.copy2(args.geo_stats, args.out / 'assets/geo_stats.json')

    micro_count = math.ceil(BATCH_SIZE / args.micro_batch)
    padded = micro_count * args.micro_batch > BATCH_SIZE
    logging.info('Batch effective=%d physical=%d micro=%d devices=%d masked_padding=%d',
                 BATCH_SIZE, micro_count * args.micro_batch, args.micro_batch, devices,
                 micro_count * args.micro_batch - BATCH_SIZE)
    mesh = sharding.make_mesh(devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    schedule = optimizer.CosineDecaySchedule(warmup_steps=500, peak_lr=2.5e-5, decay_steps=args.steps, decay_lr=2.5e-6)
    config = PhysTTTPi0Config(
        pi05=True,
        action_horizon=ACTION_HORIZON,
        max_token_len=TOKEN_LENGTH,
        use_physttt=True,
        use_rel_prefix=True,
        use_ph_fm=True,
        disable_vis_gate=True,
    )
    seed = int(args.seed)
    rng = jax.random.key(seed)
    graph, params, param_sharding, opt_state, opt_sharding, tx = initialize(args.base, mesh, rng, schedule, config)
    ema = jax.jit(lambda model_params: jax.tree.map(jnp.copy, model_params),
                  in_shardings=(param_sharding,), out_shardings=param_sharding)(params)
    train = jax.jit(
        update_function(graph, tx, micro_count, padded),
        in_shardings=(param_sharding, opt_sharding, param_sharding, replicated, data_sharding),
        out_shardings=(param_sharding, opt_sharding, param_sharding, replicated, replicated),
        donate_argnums=(0, 1, 2),
    )

    with ocp.CheckpointManager(
        args.out / 'checkpoints',
        options=ocp.CheckpointManagerOptions(max_to_keep=4, keep_period=5000, enable_async_checkpointing=False),
    ) as checkpoints, ThreadPoolExecutor(max_workers=1) as prefetch:
        start = checkpoints.latest_step() or 0
        if start > 0:
            state = checkpoints.restore(start, args=ocp.args.Composite(
                params=ocp.args.StandardRestore({'params': ema.to_pure_dict()}),
                training=ocp.args.StandardRestore(dict(params=params.to_pure_dict(), opt_state=opt_state)),
            ))
            params.replace_by_pure_dict(state.training['params'])
            opt_state = state.training['opt_state']
            ema.replace_by_pure_dict(state.params['params'])
            logging.info('Restored complete training state at step %d', start)
        if start >= args.steps:
            return
        future = prefetch.submit(dataset.batch, start, args.micro_batch, seed)
        began = time.monotonic()
        for step_num in range(start + 1, args.steps + 1):
            step_started = time.monotonic()
            batch = jax.device_put(future.result(), data_sharding)
            if step_num < args.steps:
                future = prefetch.submit(dataset.batch, step_num, args.micro_batch, seed)
            with sharding.set_mesh(mesh):
                params, opt_state, ema, loss_val, grad_val = train(
                    params, opt_state, ema, jax.random.fold_in(rng, step_num), batch,
                )
            loss_f, grad_f = float(loss_val), float(grad_val)
            if not (math.isfinite(loss_f) and math.isfinite(grad_f)):
                raise FloatingPointError(f'Non-finite training metrics at step {step_num}: loss={loss_f} grad={grad_f}')
            save = step_num == args.first_checkpoint or step_num % args.checkpoint_interval == 0 or step_num == args.steps
            if step_num <= 10 or step_num % 50 == 0 or save:
                elapsed = round(time.monotonic() - began, 2)
                row = dict(step=step_num, loss=loss_f, grad_norm=grad_f, elapsed_s=elapsed,
                           s_per_step=round(time.monotonic() - step_started, 3))
                atomic_json(args.out / 'progress.json', row)
                logging.info('step %d/%d loss %.6f grad %.5f elapsed %.1fs', step_num, args.steps, loss_f, grad_f, elapsed)
            if save:
                checkpoints.save(step_num, args=ocp.args.Composite(
                    params=ocp.args.StandardSave({'params': ema.to_pure_dict()}),
                    training=ocp.args.StandardSave(dict(params=params.to_pure_dict(), opt_state=opt_state)),
                ))
                checkpoints.wait_until_finished()
                atomic_json(args.out / 'last-checkpoint.json', dict(step=step_num, path=str(args.out / 'checkpoints' / str(step_num))))
                logging.info('Saved PhysTTT-Rel-pi0.5 EMA checkpoint at step %d', step_num)

    atomic_json(args.out / 'completed.json', dict(steps=args.steps, elapsed_s=round(time.monotonic() - began, 2)))


if __name__ == '__main__':
    main()
