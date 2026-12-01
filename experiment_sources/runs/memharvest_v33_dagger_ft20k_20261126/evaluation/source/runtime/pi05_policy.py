"""Native OpenPI pi0.5 inference server, HTTP client, and preprocessing utilities.

Bridges the OpenPI JAX runtime (Python 3.11) and the MuJoCo 3.12 simulation /
Harness runtime (Python 3.12) while keeping preprocessing byte-identical to
`prepare_dataset.py` and `train_pi05_h800.py`.
"""

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
from pathlib import Path
from time import perf_counter
from threading import Lock
from urllib.parse import parse_qs, urlparse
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
                 num_steps: int = 10, compilation_cache: Path | None = None):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from openpi.models import model as model_api
        from openpi.models import pi0_config, tokenizer
        from openpi.shared import array_typing

        self.checkpoint_dir = Path(checkpoint_dir)
        self.assets_dir = Path(assets_dir)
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

        @nnx.jit
        def _sample(model, key, obs, steps):
            return model.sample_actions(key, obs, num_steps=steps)

        self._sample = _sample
        logging.info('Loaded pi0.5 EMA checkpoint from %s (num_steps=%d)', params_dir, self.num_steps)

    def predict(self, env_rgb_256: np.ndarray, wrist_rgb_256: np.ndarray, state_8: np.ndarray,
                skill: str = 'S', *, num_steps: int | None = None, seed: int = 0) -> np.ndarray:
        if skill not in PROMPTS:
            raise ValueError(f'Unknown skill {skill!r}, expected one of {sorted(PROMPTS)}')
        env_img = normalize_image(resized_environment(env_rgb_256))[None]
        wrist_img = normalize_image(resize_wrist(wrist_rgb_256))[None]
        s_norm = normalize_state(state_8, self.stats)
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
        raw_actions = np.asarray(self._sample(self.model, key, obs, steps))
        return unnormalize_actions(raw_actions, self.stats)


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
                started = perf_counter()
                # Concurrent evaluators share the same JAX model and its GPU memory budget.
                with inference_lock:
                    actions = policy.predict(env_rgb, wrist_rgb, state, skill=skill, num_steps=num_steps, seed=seed)
                latency = perf_counter() - started
                self._send_json(200, {'actions': actions.tolist(), 'latency_s': round(latency, 5)})
            except Exception as exc:
                logging.exception('Inference failed')
                self._send_json(400, {'error': str(exc)})

    return PolicyHandler


class Pi05PolicyClient:
    """Stdlib HTTP client to query a running `Pi05PolicyServer` from any Python env."""

    def __init__(self, base_url: str, *, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip('/')
        self.timeout_s = float(timeout_s)

    def health(self) -> dict:
        with urllib.request.urlopen(f'{self.base_url}/health', timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode('utf-8'))

    def predict(self, env_rgb_256: np.ndarray, wrist_rgb_256: np.ndarray, state_8: np.ndarray,
                skill: str = 'S', *, num_steps: int | None = None, seed: int = 0) -> np.ndarray:
        payload = pack_infer_payload(env_rgb_256, wrist_rgb_256, state_8)
        qs = f'skill={skill}&seed={int(seed)}'
        if num_steps is not None:
            qs += f'&num_steps={int(num_steps)}'
        req = urllib.request.Request(
            f'{self.base_url}/infer?{qs}',
            data=payload,
            headers={'Content-Type': 'application/octet-stream'},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            result = json.loads(resp.read().decode('utf-8'))
        return np.asarray(result['actions'], dtype=np.float32)


def serve(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    policy = Pi05LocalPolicy(
        args.checkpoint,
        args.assets,
        num_steps=args.num_steps,
        compilation_cache=args.compilation_cache,
    )
    if args.warmup:
        dummy_env = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_wrist = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_state = np.zeros((PHYSICAL_DIM,), dtype=np.float32)
        started = perf_counter()
        policy.predict(dummy_env, dummy_wrist, dummy_state, skill='S', seed=0)
        logging.info('Warmup inference finished in %.2fs', perf_counter() - started)
    metadata = {
        'checkpoint': str(args.checkpoint),
        'assets': str(args.assets),
        'action_horizon': ACTION_HORIZON,
        'num_steps': args.num_steps,
    }
    server = ThreadingHTTPServer((args.host, args.port), make_policy_handler(policy, metadata))
    logging.info('Serving pi0.5 policy at http://%s:%d', args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    srv = sub.add_parser('serve', help='Serve a trained pi0.5 Orbax EMA checkpoint over HTTP')
    srv.add_argument('--checkpoint', type=Path, required=True, help='Checkpoint step directory (contains params/)')
    srv.add_argument('--assets', type=Path, required=True, help='Assets directory containing norm_stats.json')
    srv.add_argument('--host', default='127.0.0.1')
    srv.add_argument('--port', type=int, default=23850)
    srv.add_argument('--num-steps', type=int, default=10)
    srv.add_argument('--compilation-cache', type=Path)
    srv.add_argument('--no-warmup', dest='warmup', action='store_false')
    args = parser.parse_args()
    if args.command == 'serve':
        serve(args)


if __name__ == '__main__':
    main()
