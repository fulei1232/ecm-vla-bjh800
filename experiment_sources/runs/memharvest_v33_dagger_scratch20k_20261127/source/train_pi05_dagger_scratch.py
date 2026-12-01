"""Train native OpenPI pi0.5 from pi05_base on the validated DAgger/replay mixture with recomputed norm_stats."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
from pathlib import Path
import time

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from openpi.models import pi0_config, tokenizer
from openpi.shared import array_typing, normalize
from openpi.training import optimizer, sharding
import optax
import orbax.checkpoint as ocp


PROMPTS = {
    'S': 'pick the fruit, place it in the basket, and return to the rest pose.',
    'R': 'open the gripper and return to the rest pose.',
}
ACTION_HORIZON = 20
ACTION_DIM = 32
PHYSICAL_DIM = 8
TOKEN_LENGTH = 64
BATCH_SIZE = 64
MIX = {'D': 32, 'S': 23, 'R': 9}


def atomic_json(path, payload):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    temp.replace(path)


class Batches:
    def __init__(self, prepared, records):
        self.prepared = prepared
        self.records = records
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
        # Recompute normalization statistics freshly over the full D+S+R mixture.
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
        return np.asarray(images[frame], dtype=np.float32) / 127.5 - 1.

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
        # Ballast makes the leading dimension shardable and has zero loss weight.
        pairs.extend(pairs[:padded_size - BATCH_SIZE])
        return pairs

    def batch(self, step, micro_batch, seed):
        pairs = self.sample_pairs(step, micro_batch, seed)
        padded_size = len(pairs)
        frames = np.stack(list(self.frame_workers.map(self.read_frame, pairs)), axis=0)
        valid = np.ones(padded_size, dtype=bool)
        state = np.zeros((padded_size, ACTION_DIM), dtype=np.float32)
        actions = np.zeros((padded_size, ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
        tokens, masks = [], []
        q01, scale = self.options
        for i, (index, frame) in enumerate(pairs):
            motion = self.motion[index]
            tail = np.minimum(frame + np.arange(ACTION_HORIZON), len(motion) - 1)
            s = 2 * (motion[frame, 0] - q01[0]) / scale[0] - 1
            a = 2 * (motion[tail, 1] - q01[1]) / scale[1] - 1
            state[i, :PHYSICAL_DIM] = s
            actions[i, :, :PHYSICAL_DIM] = a
            token, mask = self.encoder.tokenize(PROMPTS[self.records[index]['kind']], s)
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
            state=reshape(state), tokenized_prompt=reshape(np.stack(tokens)), tokenized_prompt_mask=reshape(np.stack(masks)),
        ), reshape(actions), reshape(np.arange(padded_size) < BATCH_SIZE)


def initialize(base, mesh, rng, schedule):
    config = pi0_config.Pi0Config(pi05=True, action_horizon=ACTION_HORIZON, max_token_len=TOKEN_LENGTH)
    model = nnx.eval_shape(lambda: config.create(rng))
    graph, expected = nnx.split(model, nnx.Param)
    loaded = model_api.restore_params(base / 'params', restore_type=np.ndarray)
    if isinstance(loaded, dict) and set(loaded) == {'params'}:
        loaded = loaded['params']
    reference = expected.to_pure_dict()
    array_typing.check_pytree_equality(expected=reference, got=loaded, check_shapes=True, check_dtypes=False)
    loaded = jax.tree.map(lambda shape, value: np.asarray(value, dtype=shape.dtype), reference, loaded)
    expected.replace_by_pure_dict(loaded)
    parameter_sharding = sharding.fsdp_sharding(expected, mesh)
    params = jax.device_put(expected, parameter_sharding)
    tx = optimizer.create_optimizer(optimizer.AdamW(), schedule)
    opt_shape = jax.eval_shape(tx.init, params)
    opt_sharding = sharding.fsdp_sharding(opt_shape, mesh)
    opt_state = jax.jit(tx.init, in_shardings=(parameter_sharding,), out_shardings=opt_sharding)(params)
    logging.info('Loaded official pi05_base %s, %s trainable parameters', base, f'{sum(x.size for x in jax.tree.leaves(params)):,}')
    return graph, params, parameter_sharding, opt_state, opt_sharding, tx


def update_function(graph, tx, micro_count, padded):
    def loss(model, rng, batch):
        observation, actions, valid = batch
        errors = model.compute_loss(rng, observation, actions, train=True)
        if padded:
            return jnp.sum(jnp.where(valid, jnp.mean(errors, axis=-1), 0)) / BATCH_SIZE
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
        ema = jax.tree.map(lambda average, current: .999 * average + .001 * current, ema, params)
        return params, opt_state, ema, jnp.sum(losses) if padded else jnp.mean(losses), optax.global_norm(grads)

    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--micro-batch', type=int, default=33)
    parser.add_argument('--first-checkpoint', type=int, default=100)
    parser.add_argument('--checkpoint-interval', type=int, default=1000)
    parser.add_argument('--compilation-cache', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    devices = jax.device_count()
    if devices != 3 or not 0 < args.micro_batch <= BATCH_SIZE or args.micro_batch % devices:
        raise ValueError('Use three JAX devices with a microbatch divisible by three')
    if not 0 < args.first_checkpoint <= args.steps or args.checkpoint_interval <= 0:
        raise ValueError('Invalid checkpoint schedule')
    (args.out / 'assets').mkdir(parents=True, exist_ok=True)
    verified = json.loads((args.prepared / 'validated.json').read_text())
    if verified.get('status') != 'COMPLETED' or verified['episodes'] != {'S': 4000, 'R': 450} or verified['sampling_groups'] != {'D': 1000, 'S': 3000, 'R': 450}:
        raise ValueError('The DAgger/replay mixture has not passed validation')
    records = verified['records']
    if len({item['episode'] for item in records}) != 4450:
        raise ValueError('The mixture must contain 4450 unique episode IDs')
    if args.base.name != 'pi05_base':
        raise ValueError('This control experiment must initialize from official pi05_base')
    jax.config.update('jax_compilation_cache_dir', str(args.compilation_cache or args.out.parent / 'jax_cache'))
    logging.info('JAX devices: %s', jax.devices())
    logging.info('Loading data from %d validated demonstration episodes and recomputing norm_stats', len(records))
    dataset = Batches(args.prepared, records)
    normalize.save(args.out / 'assets', dataset.stats)
    micro_count = math.ceil(BATCH_SIZE / args.micro_batch)
    options = dict(steps=args.steps, batch_size=BATCH_SIZE, micro_batch=args.micro_batch, devices=devices,
                   gradient_accumulation=micro_count, masked_padding=micro_count * args.micro_batch - BATCH_SIZE,
                   sampling_per_batch=MIX, action_horizon=ACTION_HORIZON,
                   action_dim=ACTION_DIM, physical_dim=PHYSICAL_DIM, prompt_tokens=TOKEN_LENGTH,
                   data=str(args.prepared), weight_source=str(args.base),
                   first_checkpoint=args.first_checkpoint, checkpoint_interval=args.checkpoint_interval,
                   norm_assets='recomputed_on_D_S_R_mixture', optimizer_reset=True,
                   warmup_steps=500, peak_lr=2.5e-5, decay_lr=2.5e-6, ema=.999)
    atomic_json(args.out / 'config.json', options)
    seed = 42
    rng = jax.random.key(seed)
    mesh = sharding.make_mesh(devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    schedule = optimizer.CosineDecaySchedule(warmup_steps=500, peak_lr=2.5e-5, decay_steps=args.steps, decay_lr=2.5e-6)
    graph, params, param_sharding, opt_state, opt_sharding, tx = initialize(args.base, mesh, rng, schedule)
    ema = jax.jit(lambda model_params: jax.tree.map(jnp.copy, model_params),
                  in_shardings=(param_sharding,), out_shardings=param_sharding)(params)
    train = jax.jit(update_function(graph, tx, micro_count, BATCH_SIZE % args.micro_batch != 0),
                    in_shardings=(param_sharding, opt_sharding, param_sharding, replicated, data_sharding),
                    out_shardings=(param_sharding, opt_sharding, param_sharding, replicated, replicated),
                    donate_argnums=(0, 1, 2))
    with ocp.CheckpointManager(
        args.out / 'checkpoints',
        options=ocp.CheckpointManagerOptions(max_to_keep=2, keep_period=10000, enable_async_checkpointing=False),
    ) as checkpoints, ThreadPoolExecutor(max_workers=1) as prefetch:
        start = checkpoints.latest_step()
        if start is None:
            start = 0
        else:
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
        for step in range(start + 1, args.steps + 1):
            batch = jax.device_put(future.result(), data_sharding)
            if step < args.steps:
                future = prefetch.submit(dataset.batch, step, args.micro_batch, seed)
            with sharding.set_mesh(mesh):
                params, opt_state, ema, loss, gradient_norm = train(
                    params, opt_state, ema, jax.random.fold_in(rng, step), batch,
                )
            loss, gradient_norm = float(loss), float(gradient_norm)
            if not math.isfinite(loss) or not math.isfinite(gradient_norm):
                raise FloatingPointError(f'Non-finite training metrics at step {step}')
            save = step == args.first_checkpoint or step % args.checkpoint_interval == 0 or step == args.steps
            if step <= 10 or step % 50 == 0 or save:
                elapsed = time.monotonic() - began
                row = dict(step=step, loss=loss, grad_norm=gradient_norm, elapsed_s=round(elapsed, 2))
                atomic_json(args.out / 'progress.json', row)
                logging.info('step %d/%d loss %.6f grad %.5f elapsed %.1fs', step, args.steps, loss, gradient_norm, elapsed)
            if save:
                checkpoints.save(step, args=ocp.args.Composite(
                    params=ocp.args.StandardSave({'params': ema.to_pure_dict()}),
                    training=ocp.args.StandardSave(dict(params=params.to_pure_dict(), opt_state=opt_state)),
                ))
                if checkpoints.latest_step() != step:
                    raise RuntimeError(f'Checkpoint did not commit at optimizer step {step}')
                atomic_json(args.out / 'last-checkpoint.json', dict(step=step, path=str(args.out / 'checkpoints' / str(step))))
        atomic_json(args.out / 'completed.json', dict(steps=args.steps))


if __name__ == '__main__':
    main()
