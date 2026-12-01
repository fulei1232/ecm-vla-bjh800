"""Native OpenPI pi0.5 inference server, HTTP client, and preprocessing utilities.

Bridges the OpenPI JAX runtime (Python 3.11) and the MuJoCo 3.12 simulation /
Harness runtime (Python 3.12) while keeping preprocessing byte-identical to
`prepare_dataset.py` and `train_pi05_h800.py`.
"""

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import importlib.util
import json
import logging
import sys
from pathlib import Path
from time import perf_counter
from threading import Lock
from urllib.parse import parse_qs, urlencode, urlparse
import urllib.request

import numpy as np
from PIL import Image


PROMPTS = {
    'S': 'pick the fruit, place it in the basket, and return to the rest pose.',
    'R': 'open the gripper and return to the rest pose.',
}
ACTION_HORIZON = 20
ACTION_DIM = 32
PHYSICAL_DIM = 8
TOKEN_LENGTH = 64
OPEN_M = 0.04
SAMPLE_HZ = 10
DEFAULT_RADIUS_PADDING_MM = 0.0
DEFAULT_STEM_EXTENSION_MM = 12.0
NORM_EPS = 1e-6
CUSTOM_MODES = ('physttt', 'rel_only', 'physttt_nogate', 'seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3')
SELF_CHECK_FIELDS = ('gamma_vis', 'p_safe_close', 'p_phase', 'd_pred', 'delta_w_norm')
MODEL_RUNS = {
    'physttt': 'memharvest_v33_physttt_rel_pi05_20261127',
    'rel_only': 'memharvest_v33_rel_only_pi05_20261128',
    'physttt_nogate': 'memharvest_v33_physttt_nogate_pi05_20261128',
    'seq_physttt': 'memharvest_v33_seq_physttt_selfcheck_20261128',
    'seq_physttt_v2': 'memharvest_v33_seq_physttt_v2_20261129',
    'seq_physttt_v3': 'memharvest_v33_seq_physttt_v3_20261129',
}


def load_training_module(mode):
    root = Path('/media/fulei/fuleivla/ecm_vla/runs') / MODEL_RUNS[mode] / 'source'

    def load(name, filename):
        path = root / filename
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        # Never create bytecode beside the read-only training source.
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        return module

    if mode in ('seq_physttt_v2', 'seq_physttt_v3'):
        load('phys_ttt_pi0', 'phys_ttt_pi0.py')
        mod = 'seq_physttt_v3_pi0' if mode == 'seq_physttt_v3' else 'seq_physttt_v2_pi0'
        return load(mod, mod + '.py')
    if mode == 'seq_physttt':
        load('phys_ttt_reference', 'phys_ttt_reference.py')
        return load('seq_physttt_pi0', 'seq_physttt_pi0.py')
    return load('runtime_' + mode, 'phys_ttt_pi0.py')


def custom_config(module, mode):
    common = dict(pi05=True, action_horizon=ACTION_HORIZON, max_token_len=TOKEN_LENGTH)
    if mode in ('seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
        return module.SeqPhysTTTPi0Config(**common)
    flags = dict(use_physttt=mode != 'rel_only', use_rel_prefix=True, use_ph_fm=True)
    if mode == 'physttt_nogate':
        flags['disable_vis_gate'] = True
    return module.PhysTTTPi0Config(**common, **flags)


def mode_metadata(mode):
    if mode == 'vanilla':
        return {}
    arch = {'physttt': 'PhysTTT-Rel-pi0.5', 'rel_only': 'Rel-Only-pi0.5',
            'physttt_nogate': 'PhysTTT-NoGate-pi0.5', 'seq_physttt': 'SeqPhysTTT-SelfCheck-pi0.5',
            'seq_physttt_v2': 'SeqPhysTTT-v2-pi0.5', 'seq_physttt_v3': 'SeqPhysTTT-v3-pi0.5'}
    result = dict(arch=arch[mode], use_physttt=mode != 'rel_only',
                  use_rel_prefix=True, use_ph_fm=True)
    if mode == 'physttt_nogate':
        result['disable_vis_gate'] = True
    if mode == 'physttt':
        result.update(use_self_check=True, partial_self_check=True)
    if mode in ('seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
        result.update(use_seq_physttt=True, use_self_check=True)
    return result


def validate_memory_fields(session_id, reset_memory=False):
    if not isinstance(session_id, str) or not session_id.strip() or len(session_id) > 128:
        raise ValueError('seq_physttt requires an explicit non-empty session_id (max 128 characters)')
    if type(reset_memory) is not bool:
        raise ValueError('reset_memory must be a boolean')
    return dict(session_id=session_id, reset_memory=reset_memory)


def validate_self_check(checks, *, partial=False):
    result = {}
    for name in SELF_CHECK_FIELDS:
        if name == 'delta_w_norm' and name not in checks:
            # Older servers have no fast-weight telemetry; do not invent a measured zero.
            result[name] = None
            continue
        if checks.get(name) is None and (name == 'delta_w_norm' or partial and name in ('p_safe_close', 'd_pred')):
            result[name] = None
            continue
        value = np.asarray(checks[name])
        if value.size != 1 or not np.isfinite(value).all():
            raise ValueError(f'self_check.{name} must be a finite scalar')
        result[name] = float(value.reshape(-1)[0])
        if result[name] < 0 or (name not in ('d_pred', 'delta_w_norm') and result[name] > 1):
            raise ValueError(f'Invalid self_check.{name}')
    return result


@dataclass(frozen=True)
class QuantileStats:
    state_q01: np.ndarray
    state_scale: np.ndarray
    action_q01: np.ndarray
    action_scale: np.ndarray


def load_norm_stats(assets_dir: Path) -> QuantileStats:
    """Load quantile normalization stats written by `train_pi05_h800.py`."""
    path = Path(assets_dir)
    if path.is_dir():
        path = path / 'norm_stats.json'
    payload = json.loads(path.read_text(encoding='utf-8'))
    stats = payload['norm_stats']
    sq01 = np.asarray(stats['state']['q01'], dtype=np.float32)
    sq99 = np.asarray(stats['state']['q99'], dtype=np.float32)
    aq01 = np.asarray(stats['actions']['q01'], dtype=np.float32)
    aq99 = np.asarray(stats['actions']['q99'], dtype=np.float32)
    if sq01.shape != (PHYSICAL_DIM,) or aq01.shape != (PHYSICAL_DIM,):
        raise ValueError(f'Expected {PHYSICAL_DIM}-dim norm stats, got {sq01.shape} and {aq01.shape}')
    return QuantileStats(
        state_q01=sq01,
        state_scale=(sq99 - sq01 + NORM_EPS).astype(np.float32),
        action_q01=aq01,
        action_scale=(aq99 - aq01 + NORM_EPS).astype(np.float32),
    )


def resized_environment(rgb: np.ndarray) -> np.ndarray:
    """Letterbox 640x480 environment RGB to 256x192 centered inside 256x256."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'Expected uint8 HxWx3 RGB, got {rgb.shape} {rgb.dtype}')
    if rgb.shape[:2] == (256, 256):
        return rgb.copy()
    resized = np.zeros((256, 256, 3), dtype=np.uint8)
    resized[32:224] = np.asarray(Image.fromarray(rgb).resize((256, 192), Image.Resampling.BILINEAR))
    return resized


def resize_wrist(rgb: np.ndarray) -> np.ndarray:
    """Ensure wrist RGB is 256x256 uint8 without modifying content."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'Expected uint8 HxWx3 wrist RGB, got {rgb.shape} {rgb.dtype}')
    if rgb.shape[:2] == (256, 256):
        return rgb
    return np.asarray(Image.fromarray(rgb).resize((256, 256), Image.Resampling.BILINEAR))


def normalize_image(rgb_256: np.ndarray) -> np.ndarray:
    if rgb_256.dtype != np.uint8 or rgb_256.shape != (256, 256, 3):
        raise ValueError(f'Expected (256, 256, 3) uint8 image, got {rgb_256.shape} {rgb_256.dtype}')
    return np.asarray(rgb_256, dtype=np.float32) / 127.5 - 1.0


def normalize_state(state_8: np.ndarray, stats: QuantileStats) -> np.ndarray:
    state = np.asarray(state_8, dtype=np.float32)
    if state.shape != (PHYSICAL_DIM,) or not np.isfinite(state).all():
        raise ValueError(f'Expected finite ({PHYSICAL_DIM},) state, got {state.shape}')
    return (2.0 * (state - stats.state_q01) / stats.state_scale - 1.0).astype(np.float32)


def unnormalize_actions(actions_norm: np.ndarray, stats: QuantileStats) -> np.ndarray:
    arr = np.asarray(actions_norm, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f'Expected batch size 1, got {arr.shape}')
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < PHYSICAL_DIM:
        raise ValueError(f'Expected (H, >={PHYSICAL_DIM}) actions, got {arr.shape}')
    physical = (arr[:, :PHYSICAL_DIM] + 1.0) * 0.5 * stats.action_scale + stats.action_q01
    return physical.astype(np.float32)


def encode_state(arm_qpos: np.ndarray, jaw_qpos_m: float, open_m: float = OPEN_M) -> np.ndarray:
    arm = np.asarray(arm_qpos, dtype=np.float32)
    if arm.shape != (7,):
        raise ValueError(f'Expected 7 arm joint positions, got {arm.shape}')
    jaw_norm = float(2.0 * jaw_qpos_m / open_m - 1.0)
    return np.concatenate([arm, np.array([jaw_norm], dtype=np.float32)])


def action_to_ctrl(action_8: np.ndarray, prev_arm_cmd: np.ndarray | None = None,
                   *, smooth_alpha: float = 0.5, open_m: float = OPEN_M) -> tuple[np.ndarray, float]:
    """Map an 8-dim predicted physical action to (7-dim smoothed arm ctrl, jaw half-opening m)."""
    action = np.asarray(action_8, dtype=np.float64)
    if action.shape != (PHYSICAL_DIM,) or not np.isfinite(action).all():
        raise ValueError(f'Expected finite ({PHYSICAL_DIM},) action, got {action.shape}')
    arm_target = action[:7]
    if prev_arm_cmd is not None:
        arm_cmd = smooth_alpha * arm_target + (1.0 - smooth_alpha) * np.asarray(prev_arm_cmd, dtype=np.float64)
    else:
        arm_cmd = arm_target.copy()
    jaw_m = float(np.clip((action[7] + 1.0) * 0.5 * open_m, 0.0, open_m))
    return arm_cmd, jaw_m


class Pi05LocalPolicy:
    """In-process JAX OpenPI pi0.5 inference model (runs in robomme_policy_learning .venv)."""

    def __init__(self, checkpoint_dir: Path, assets_dir: Path, *,
                 num_steps: int = 10, compilation_cache: Path | None = None,
                 policy_mode: str = 'vanilla', geo_stats_path: Path | None = None,
                 cf_eta_zero=False, cf_force_write=False, cf_shuffle_w=False):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from openpi.models import model as model_api
        from openpi.models import pi0_config, tokenizer
        from openpi.shared import array_typing

        self.checkpoint_dir = Path(checkpoint_dir)
        self.assets_dir = Path(assets_dir)
        if policy_mode not in ('vanilla', *CUSTOM_MODES):
            raise ValueError(f'Unknown policy mode {policy_mode!r}')
        self.policy_mode = policy_mode
        self.use_physttt = policy_mode in ('physttt', 'physttt_nogate', 'seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3')
        self.use_seq_physttt = policy_mode in ('seq_physttt', 'seq_physttt_v2', 'seq_physttt_v3')
        self.use_seq_physttt_v2 = policy_mode in ('seq_physttt_v2', 'seq_physttt_v3')
        self.cf_shuffle_w = cf_shuffle_w
        self._cf_session_weights = {}
        self._session_buffers = {}
        self._memory_lock = Lock()
        self.use_observed_state = policy_mode in CUSTOM_MODES
        self.use_self_check = self.use_seq_physttt or policy_mode == 'physttt'
        self.num_steps = int(num_steps)
        self.stats = load_norm_stats(self.assets_dir)
        self.encoder = tokenizer.PaligemmaTokenizer(TOKEN_LENGTH)
        self._jax = jax
        self._jnp = jnp
        self._model_api = model_api

        if compilation_cache is not None:
            Path(compilation_cache).mkdir(parents=True, exist_ok=True)
            jax.config.update('jax_compilation_cache_dir', str(compilation_cache))

        params_dir = self.checkpoint_dir / 'params' if (self.checkpoint_dir / 'params').is_dir() else self.checkpoint_dir
        if self.use_observed_state:
            module = load_training_module(policy_mode)
            if policy_mode in ('physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
                from mechanistic import install
                install(module, policy_mode, eta_zero=cf_eta_zero, force_write=cf_force_write,
                        shuffle_w=cf_shuffle_w)
            self._encode_physttt_state = module.encode_physttt_state
            self._seq_module = module if self.use_seq_physttt else None
            self.geo_stats = json.loads(Path(geo_stats_path or self.assets_dir / 'geo_stats.json').read_text())
            config = custom_config(module, policy_mode)
        else:
            config = pi0_config.Pi0Config(pi05=True, action_horizon=ACTION_HORIZON, max_token_len=TOKEN_LENGTH)
        rng = jax.random.key(0)
        abstract = nnx.eval_shape(lambda: config.create(rng))
        graph, expected = nnx.split(abstract, nnx.Param)
        loaded = model_api.restore_params(params_dir, restore_type=np.ndarray)
        if isinstance(loaded, dict) and set(loaded.keys()) == {'params'}:
            loaded = loaded['params']
        reference = expected.to_pure_dict()
        array_typing.check_pytree_equality(expected=reference, got=loaded, check_shapes=True, check_dtypes=False)
        loaded = jax.tree.map(lambda shape, value: np.asarray(value, dtype=shape.dtype), reference, loaded)
        expected.replace_by_pure_dict(loaded)
        self.model = nnx.merge(graph, jax.device_put(expected))

        if cf_shuffle_w:
            owner = self.model.seq if self.use_seq_physttt_v2 else self.model
            shape = (1, 64, 64) if self.use_seq_physttt_v2 else (1, *self.model.ttt_w0.kernel.shape)
            owner.cf_donor = nnx.Variable(jnp.zeros(shape, dtype=jnp.float32))
            owner.cf_has_donor = nnx.Variable(jnp.array(False))

        @nnx.jit
        def _sample(model, key, obs, steps):
            return model.sample_actions(key, obs, num_steps=steps)

        self._sample = _sample
        if self.use_seq_physttt_v2:
            @nnx.jit
            def _sample_v2(model, key, obs, sequence, steps):
                return model.sample_actions(key, obs, sequence=sequence, num_steps=steps, return_state=True)
            self._sample_v2 = _sample_v2
        elif self.use_seq_physttt:
            @nnx.jit
            def _sample_seq(model, key, obs, frame, memory, reset_mask, steps):
                return model.sample_actions(key, obs, frame=frame, memory=memory,
                    reset_mask=reset_mask, num_steps=steps, return_state=True)
            self._sample_seq = _sample_seq
            self._initial_memory = np.asarray(self.model.reset_memory(1)).copy()
            if self._initial_memory.shape != (1, 64, 64):
                raise ValueError('Expected A6 (1, 64, 64) fast weights')
            self._session_memory = {}
            self._memory_lock = Lock()
        if policy_mode == 'physttt':
            @nnx.jit
            def _sample_phys(model, key, obs, steps):
                return model.sample_actions(key, obs, num_steps=steps), model.fast_weight_read(obs)[1]
            self._sample_phys = _sample_phys
        logging.info('Loaded pi0.5 EMA checkpoint from %s (num_steps=%d)', params_dir, self.num_steps)

    def predict(self, env_rgb_256: np.ndarray, wrist_rgb_256: np.ndarray, state_8: np.ndarray,
                skill: str = 'S', *, num_steps: int | None = None, seed: int = 0,
                target_center_m=None, target_radius_m=None, neighbors=None, prev_state_8=None,
                is_occluded: bool = False, contact_active: bool | None = None,
                session_id: str | None = None, reset_memory: bool = False) -> np.ndarray | dict:
        if skill not in PROMPTS:
            raise ValueError(f'Unknown skill {skill!r}, expected one of {sorted(PROMPTS)}')
        env_img = normalize_image(resized_environment(env_rgb_256))[None]
        wrist_img = normalize_image(resize_wrist(wrist_rgb_256))[None]
        s_norm = normalize_state(state_8, self.stats)
        if self.use_observed_state:
            fields = validate_physttt_fields(dict(target_center_m=target_center_m, target_radius_m=target_radius_m,
                neighbors=neighbors, prev_state_8=prev_state_8, is_occluded=is_occluded, contact_active=contact_active))
            if self.use_seq_physttt:
                validate_memory_fields(session_id, reset_memory)
                frame = self._encode_seq_frame(s_norm, state_8, fields, skill, env_img[0], wrist_img[0])
                padded_state = frame['state']
            else:
                padded_state = self._encode_physttt_state(
                    s_norm, state_8, fields['prev_state_8'], fields['target_center_m'], fields['target_radius_m'],
                    fields['neighbors'], skill, self.geo_stats,
                    is_occluded=fields['is_occluded'], contact_active=fields['contact_active'])[None]
        else:
            padded_state = np.zeros((1, ACTION_DIM), dtype=np.float32)
            padded_state[0, :PHYSICAL_DIM] = s_norm
        token, mask = self.encoder.tokenize(PROMPTS[skill], s_norm)
        if mask.all():
            raise ValueError('Prompt and 8-dim state exceeded token budget')
        obs = self._model_api.Observation(
            images={'base_0_rgb': self._jnp.asarray(env_img), 'left_wrist_0_rgb': self._jnp.asarray(wrist_img)},
            image_masks={'base_0_rgb': self._jnp.ones((1,), dtype=bool), 'left_wrist_0_rgb': self._jnp.ones((1,), dtype=bool)},
            state=self._jnp.asarray(padded_state),
            tokenized_prompt=self._jnp.asarray(token.astype(np.int32)[None]),
            tokenized_prompt_mask=self._jnp.asarray(mask[None]),
        )
        steps = self.num_steps if num_steps is None else int(num_steps)
        key = self._jax.random.key(int(seed))
        if getattr(self, 'use_seq_physttt_v2', False):
            return self._predict_v2(key, obs, frame, steps, session_id, reset_memory)
        if getattr(self, 'policy_mode', None) == 'physttt':
            session_id = session_id or '__legacy__'
            validate_memory_fields(session_id, reset_memory)
            with self._memory_lock:
                self._prepare_donor(session_id, reset_memory)
                raw, checks = self._sample_phys(self.model, key, obs, steps)
                actions = unnormalize_actions(np.asarray(raw), self.stats)
                checks = dict(checks, p_safe_close=None, d_pred=None)
                result = validate_self_check(checks, partial=True)
                self._commit_donor(session_id, checks)
                return dict(actions=actions, self_check=result)
        if self.use_seq_physttt:
            return self._predict_seq(key, obs, frame, steps, session_id, reset_memory)
        raw_actions = np.asarray(self._sample(self.model, key, obs, steps))
        return unnormalize_actions(raw_actions, self.stats)

    def _encode_seq_frame(self, norm, raw, fields, skill, env_image, wrist_image):
        raw = np.asarray(raw, dtype=np.float32)
        prev = fields['prev_state_8']
        prev = raw if prev is None else np.asarray(prev, dtype=np.float32)
        info = dict(center_m=fields['target_center_m'], radius_m=fields['target_radius_m'],
                    neighbors=fields['neighbors'])
        state, proprio = self._seq_module.encode_frame(norm, raw, prev, info, skill, self.geo_stats)
        state[12] = float(skill == 'S')
        observed = float(skill == 'S' and info['center_m'] is not None and not fields['is_occluded'])
        if not observed:
            state[self._seq_module.ANCHOR_CHANNELS] = 0.
        # v2 retains the A5 direct geometry/phase channels; only v1 trained them zeroed.
        if not getattr(self, 'use_seq_physttt_v2', False):
            state[27:29] = 0.
        visual = self._seq_module.pooled_rgb(np.stack([env_image, wrist_image]))
        return {k: self._jnp.asarray(v) for k, v in dict(
            state=state[None], proprio=proprio[None], visual=visual[None],
            observed=np.asarray([observed], dtype=np.float32)).items()}

    def _predict_seq(self, key, obs, frame, steps, session_id, reset_memory):
        validate_memory_fields(session_id, reset_memory)
        # Read, recurrence and commit are atomic, including in-process callers.
        with self._memory_lock:
            previous = self._initial_memory if reset_memory else self._session_memory.get(session_id, self._initial_memory)
            raw, memory, checks = self._sample_seq(self.model, key, obs, frame,
                self._jnp.asarray(previous), self._jnp.asarray([reset_memory]), steps)
            actions = unnormalize_actions(np.asarray(raw), self.stats)
            memory = np.asarray(memory)
            checks = validate_self_check(dict(checks, delta_w_norm=np.linalg.norm(memory - previous)))
            if actions.shape != (ACTION_HORIZON, PHYSICAL_DIM) or not np.isfinite(actions).all():
                raise ValueError('Invalid seq_physttt actions')
            if memory.shape != (1, 64, 64) or not np.isfinite(memory).all():
                raise ValueError('Invalid seq_physttt memory')
            self._session_memory[session_id] = memory.copy()
            return dict(actions=actions, self_check=checks)

    def _prepare_donor(self, session_id, reset):
        if not self.cf_shuffle_w:
            return
        if reset:
            self._cf_session_weights.pop(session_id, None)
        donor = next((w for sid, w in reversed(self._cf_session_weights.items()) if sid != session_id), None)
        owner = self.model.seq if self.use_seq_physttt_v2 else self.model
        owner.cf_has_donor.value = self._jnp.asarray(donor is not None)
        owner.cf_donor.value = self._jnp.asarray(donor if donor is not None else np.zeros_like(owner.cf_donor.value))

    def _commit_donor(self, session_id, checks):
        if self.cf_shuffle_w:
            self._cf_session_weights.pop(session_id, None)
            self._cf_session_weights[session_id] = np.asarray(checks['_fast_weights']).copy()

    def _predict_v2(self, key, obs, frame, steps, session_id, reset_memory):
        validate_memory_fields(session_id, reset_memory)
        with self._memory_lock:
            buffer = self._session_buffers.get(session_id)
            if buffer is None:
                buffer = self._seq_module.SlidingWindowBuffer(L=4)
            old_frames = buffer.frames[:]
            try:
                sequence = buffer.push(frame, reset=reset_memory)
                self._prepare_donor(session_id, reset_memory)
                raw, _, checks = self._sample_v2(self.model, key, obs,
                    {k: self._jnp.asarray(v) for k, v in sequence.items()}, steps)
                actions = unnormalize_actions(np.asarray(raw), self.stats)
                if actions.shape != (ACTION_HORIZON, PHYSICAL_DIM) or not np.isfinite(actions).all():
                    raise ValueError('Invalid seq_physttt_v2 actions')
                checks = dict(checks)
                checks['gamma_vis'] = np.asarray(checks['gamma_vis'])[:, -1]
                result = validate_self_check(checks)
                self._commit_donor(session_id, checks)
            except BaseException:
                buffer.frames = old_frames
                raise
            self._session_buffers[session_id] = buffer
            return dict(actions=actions, self_check=result)



def pack_infer_payload(env_rgb_256: np.ndarray, wrist_rgb_256: np.ndarray, state_8: np.ndarray) -> bytes:
    buf = BytesIO()
    np.savez(
        buf,
        env_rgb=np.ascontiguousarray(resized_environment(env_rgb_256), dtype=np.uint8),
        wrist_rgb=np.ascontiguousarray(resize_wrist(wrist_rgb_256), dtype=np.uint8),
        state=np.ascontiguousarray(state_8, dtype=np.float32),
    )
    return buf.getvalue()


def unpack_infer_payload(body: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(BytesIO(body), allow_pickle=False) as archive:
        return archive['env_rgb'], archive['wrist_rgb'], archive['state']


def validate_physttt_fields(fields):
    """Validate optional observed geometry and per-request history at the HTTP boundary."""
    def vector(value, size, name):
        if value is None:
            return None
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f'{name} must be a finite {size}-vector')
        return array.tolist()

    def radius(value):
        if value is None:
            return None
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError('radius_m must be finite and positive')
        return value

    result = dict(target_center_m=vector(fields.get('target_center_m'), 3, 'target_center_m'),
                  target_radius_m=radius(fields.get('target_radius_m')),
                  prev_state_8=vector(fields.get('prev_state_8'), PHYSICAL_DIM, 'prev_state_8'))
    result['neighbors'] = []
    for item in fields.get('neighbors') or []:
        if len(item) != 2 or item[0] is None or item[1] is None:
            raise ValueError('neighbors must contain [center_m, radius_m] pairs')
        result['neighbors'].append([vector(item[0], 3, 'neighbor center_m'), radius(item[1])])
    for name, default in (('is_occluded', False), ('contact_active', None)):
        value = fields.get(name, default)
        if type(value) is not bool and not (name == 'contact_active' and value is None):
            raise ValueError(f'{name} must be a boolean' + (' or null' if name == 'contact_active' else ''))
        result[name] = value
    return result


def make_policy_handler(policy, metadata: dict):
    inference_lock = Lock()

    class PolicyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            logging.debug(fmt, *args)

        def _send_json(self, code: int, payload: dict):
            raw = json.dumps(payload).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if urlparse(self.path).path == '/health':
                self._send_json(200, {'status': 'ok', **metadata})
            else:
                self._send_json(404, {'error': 'not found'})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != '/infer':
                self._send_json(404, {'error': 'not found'})
                return
            length = int(self.headers.get('Content-Length', '0'))
            body = self.rfile.read(length)
            query = parse_qs(parsed.query)
            skill = query.get('skill', ['S'])[0]
            seed = int(query.get('seed', ['0'])[0])
            num_steps = int(query['num_steps'][0]) if 'num_steps' in query else None
            try:
                data = {}
                content_type = self.headers.get('Content-Type', '')
                if 'json' in content_type:
                    data = json.loads(body.decode('utf-8'))
                    env_rgb = np.asarray(data['env_rgb'], dtype=np.uint8)
                    wrist_rgb = np.asarray(data['wrist_rgb'], dtype=np.uint8)
                    state = np.asarray(data['state'], dtype=np.float32)
                    skill = data.get('skill', skill)
                    seed = int(data.get('seed', seed))
                    if 'num_steps' in data and data['num_steps'] is not None:
                        num_steps = int(data['num_steps'])
                else:
                    env_rgb, wrist_rgb, state = unpack_infer_payload(body)
                observed = {}
                if metadata.get('use_physttt', False) or metadata.get('use_rel_prefix', False):
                    if all(k in query for k in ('cx', 'cy', 'cz')):
                        observed['target_center_m'] = [float(query[k][0]) for k in ('cx', 'cy', 'cz')]
                    if 'cr' in query:
                        observed['target_radius_m'] = float(query['cr'][0])
                    for name, alias in (('neighbors', 'nb'), ('prev_state_8', 'prev_state_8'),
                                        ('is_occluded', 'is_occluded'), ('contact_active', 'contact_active')):
                        if alias in query:
                            observed[name] = json.loads(query[alias][0])
                    for name in ('target_center_m', 'target_radius_m', 'neighbors', 'prev_state_8',
                                 'is_occluded', 'contact_active'):
                        if name in data:
                            observed[name] = data[name]
                    observed = validate_physttt_fields(observed)
                if metadata.get('use_seq_physttt', False) or metadata.get('partial_self_check', False):
                    session = data.get('session_id', query.get('session_id', ['__legacy__' if metadata.get('partial_self_check') else None])[0])
                    reset = data.get('reset_memory', json.loads(query.get('reset_memory', ['false'])[0]))
                    observed.update(validate_memory_fields(session, reset))
                started = perf_counter()
                # Concurrent evaluators share the same JAX model and its GPU memory budget.
                with inference_lock:
                    actions = policy.predict(env_rgb, wrist_rgb, state, skill=skill, num_steps=num_steps, seed=seed, **observed)
                latency = perf_counter() - started
                response = dict(latency_s=round(latency, 5))
                if metadata.get('use_self_check', False):
                    response['self_check'] = validate_self_check(actions['self_check'], partial=metadata.get('partial_self_check', False))
                    actions = actions['actions']
                self._send_json(200, dict(response, actions=actions.tolist()))
            except Exception as exc:
                logging.exception('Inference failed')
                self._send_json(400, {'error': str(exc)})

    return PolicyHandler


class Pi05PolicyClient:
    """Stdlib HTTP client to query a running `Pi05PolicyServer` from any Python env."""

    def __init__(self, base_url: str, *, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip('/')
        self.timeout_s = float(timeout_s)
        self.use_physttt = False
        self.use_observed_state = False
        self.use_seq_physttt = False
        self.use_self_check = False
        self.last_self_check = None

    def health(self) -> dict:
        with urllib.request.urlopen(f'{self.base_url}/health', timeout=self.timeout_s) as resp:
            metadata = json.loads(resp.read().decode('utf-8'))
        self.use_physttt = metadata.get('use_physttt', False) is True
        self.use_seq_physttt = metadata.get('use_seq_physttt', False) is True
        self.use_self_check = metadata.get('use_self_check', False) is True
        self.partial_self_check = metadata.get('partial_self_check', False) is True
        self.use_observed_state = self.use_physttt or metadata.get('use_rel_prefix', False) is True or self.use_seq_physttt
        return metadata

    def predict(self, env_rgb_256: np.ndarray, wrist_rgb_256: np.ndarray, state_8: np.ndarray,
                skill: str = 'S', *, num_steps: int | None = None, seed: int = 0,
                target_center_m=None, target_radius_m: float | None = None,
                neighbors=None, prev_state_8=None, is_occluded: bool | None = None,
                contact_active: bool | None = None,
                session_id: str | None = None, reset_memory: bool = False) -> np.ndarray:
        payload = pack_infer_payload(env_rgb_256, wrist_rgb_256, state_8)
        qs = f'skill={skill}&seed={int(seed)}'
        if self.use_seq_physttt or self.use_self_check:
            session_id = session_id or ('__legacy__' if not self.use_seq_physttt else None)
            validate_memory_fields(session_id, reset_memory)
            qs += '&' + urlencode(dict(session_id=session_id, reset_memory=json.dumps(reset_memory)))
        if num_steps is not None:
            qs += f'&num_steps={int(num_steps)}'
        if target_center_m is not None:
            cx, cy, cz = float(target_center_m[0]), float(target_center_m[1]), float(target_center_m[2])
            if self.use_seq_physttt:
                qs += '&' + urlencode(dict(cx=cx, cy=cy, cz=cz))
            else:
                qs += f'&cx={cx:.6f}&cy={cy:.6f}&cz={cz:.6f}'
        if target_radius_m is not None:
            if self.use_seq_physttt:
                qs += '&' + urlencode(dict(cr=float(target_radius_m)))
            else:
                qs += f'&cr={float(target_radius_m):.6f}'
        observed = {}
        if neighbors is not None:
            observed['nb'] = neighbors
        if prev_state_8 is not None:
            observed['prev_state_8'] = np.asarray(prev_state_8).tolist()
        if is_occluded is not None:
            observed['is_occluded'] = is_occluded
        if contact_active is not None:
            observed['contact_active'] = contact_active
        if observed:
            qs += '&' + urlencode({k: json.dumps(v, allow_nan=False) for k, v in observed.items()})
        req = urllib.request.Request(
            f'{self.base_url}/infer?{qs}',
            data=payload,
            headers={'Content-Type': 'application/octet-stream'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            result = json.loads(resp.read().decode('utf-8'))
        self.last_self_check = validate_self_check(result['self_check'], partial=getattr(self, 'partial_self_check', False)) if self.use_self_check else None
        return np.asarray(result['actions'], dtype=np.float32)


def serve(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    policy = Pi05LocalPolicy(
        args.checkpoint,
        args.assets,
        num_steps=args.num_steps,
        compilation_cache=args.compilation_cache,
        policy_mode=args.policy_mode,
        geo_stats_path=args.geo_stats,
        cf_eta_zero=args.cf_eta_zero, cf_force_write=args.cf_force_write, cf_shuffle_w=args.cf_shuffle_w,
    )
    if args.warmup:
        dummy_env = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_wrist = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_state = np.zeros((PHYSICAL_DIM,), dtype=np.float32)
        started = perf_counter()
        policy.predict(dummy_env, dummy_wrist, dummy_state, skill='S', seed=0,
                       **(dict(session_id='__warmup__', reset_memory=True) if policy.use_seq_physttt else {}))
        if policy.use_seq_physttt:
            getattr(policy, '_session_memory', {}).pop('__warmup__', None)
        policy._session_buffers.pop('__warmup__', None)
        policy._cf_session_weights.clear()
        logging.info('Warmup inference finished in %.2fs', perf_counter() - started)
    metadata = {
        'checkpoint': str(args.checkpoint),
        'assets': str(args.assets),
        'action_horizon': ACTION_HORIZON,
        'num_steps': args.num_steps,
    }
    metadata.update(mode_metadata(args.policy_mode))
    metadata.update({flag: getattr(args, flag) for flag in ('cf_eta_zero', 'cf_force_write', 'cf_shuffle_w')})
    server = ThreadingHTTPServer((args.host, args.port), make_policy_handler(policy, metadata))
    logging.info('Serving pi0.5 policy at http://%s:%d', args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    srv = sub.add_parser('serve', help='Serve a trained pi0.5 Orbax EMA checkpoint over HTTP')
    srv.add_argument('--checkpoint', type=Path, required=True, help='Checkpoint step directory (contains params/)')
    srv.add_argument('--assets', type=Path, required=True, help='Assets directory containing norm_stats.json')
    srv.add_argument('--policy-mode', choices=('vanilla', *CUSTOM_MODES), default='vanilla')
    srv.add_argument('--geo-stats', type=Path)
    for flag in ('cf-eta-zero', 'cf-force-write', 'cf-shuffle-w'):
        srv.add_argument('--' + flag, action='store_true')
    srv.add_argument('--host', default='127.0.0.1')
    srv.add_argument('--port', type=int, default=23850)
    srv.add_argument('--num-steps', type=int, default=10)
    srv.add_argument('--compilation-cache', type=Path)
    srv.add_argument('--no-warmup', dest='warmup', action='store_false')
    args = parser.parse_args(argv)
    if any(getattr(args, flag) for flag in ('cf_eta_zero', 'cf_force_write', 'cf_shuffle_w')) and args.policy_mode not in ('physttt', 'seq_physttt_v2', 'seq_physttt_v3'):
        parser.error('Counterfactuals require physttt or seq_physttt_v2')
    return args


def main():
    args = parse_args()
    if args.command == 'serve':
        serve(args)


if __name__ == '__main__':
    main()
