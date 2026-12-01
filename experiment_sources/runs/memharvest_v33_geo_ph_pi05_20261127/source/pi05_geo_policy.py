"""Native OpenPI Geo-PH-pi0.5 / PH-Only-pi0.5 inference server over HTTP.

Loads GeoPHPi0 checkpoints (with optional GeoAdaRMS and ODE-masked PH-FM sampling)
and speaks the exact HTTP protocol of pi05_policy.py, plus optional 3D perceived
anchor query parameters (cx, cy, cz, cr) for GeoAdaRMS.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs, urlparse

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HARNESS_RT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126/source-v3/runtime')
for _p in (str(THIS_DIR), str(HARNESS_RT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geo_pi0 import GeoPHPi0Config, encode_geo_state
from pi05_policy import (
    ACTION_DIM,
    ACTION_HORIZON,
    PHYSICAL_DIM,
    PROMPTS,
    TOKEN_LENGTH,
    load_norm_stats,
    normalize_image,
    normalize_state,
    resize_wrist,
    resized_environment,
    unnormalize_actions,
    unpack_infer_payload,
)


class GeoPHLocalPolicy:
    """In-process JAX Geo-PH-pi0.5 / PH-Only-pi0.5 inference model."""

    def __init__(
        self,
        checkpoint_dir: Path,
        assets_dir: Path,
        *,
        geo_stats_path: Path | None = None,
        use_geo_adarms: bool = True,
        use_ph_fm: bool = True,
        num_steps: int = 10,
        compilation_cache: Path | None = None,
    ):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from openpi.models import model as model_api
        from openpi.models import tokenizer
        from openpi.shared import array_typing

        self.checkpoint_dir = Path(checkpoint_dir)
        self.assets_dir = Path(assets_dir)
        self.use_geo_adarms = bool(use_geo_adarms)
        self.use_ph_fm = bool(use_ph_fm)
        self.num_steps = int(num_steps)
        self.stats = load_norm_stats(self.assets_dir)
        self.geo_stats = None
        if self.use_geo_adarms:
            gpath = Path(geo_stats_path) if geo_stats_path else (self.assets_dir / 'geo_stats.json')
            self.geo_stats = json.loads(gpath.read_text(encoding='utf-8'))
        self.encoder = tokenizer.PaligemmaTokenizer(TOKEN_LENGTH)
        self._jax = jax
        self._jnp = jnp
        self._model_api = model_api

        if compilation_cache is not None:
            Path(compilation_cache).mkdir(parents=True, exist_ok=True)
            jax.config.update('jax_compilation_cache_dir', str(compilation_cache))

        params_dir = self.checkpoint_dir / 'params' if (self.checkpoint_dir / 'params').is_dir() else self.checkpoint_dir
        config = GeoPHPi0Config(
            pi05=True,
            action_horizon=ACTION_HORIZON,
            max_token_len=TOKEN_LENGTH,
            use_geo_adarms=self.use_geo_adarms,
            use_ph_fm=self.use_ph_fm,
        )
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
        logging.info(
            'Loaded GeoPHPi0 EMA checkpoint from %s (use_geo_adarms=%s, use_ph_fm=%s, num_steps=%d)',
            params_dir, self.use_geo_adarms, self.use_ph_fm, self.num_steps,
        )

    def predict(
        self,
        env_rgb_256: np.ndarray,
        wrist_rgb_256: np.ndarray,
        state_8: np.ndarray,
        skill: str = 'S',
        *,
        target_center_m: list[float] | np.ndarray | None = None,
        target_radius_m: float | None = None,
        num_steps: int | None = None,
        seed: int = 0,
    ) -> np.ndarray:
        if skill not in PROMPTS:
            raise ValueError(f'Unknown skill {skill!r}, expected one of {sorted(PROMPTS)}')
        env_img = normalize_image(resized_environment(env_rgb_256))[None]
        wrist_img = normalize_image(resize_wrist(wrist_rgb_256))[None]
        s_norm = normalize_state(state_8, self.stats)
        if self.use_geo_adarms:
            packed = encode_geo_state(
                s_norm,
                target_center_m,
                target_radius_m,
                skill,
                self.geo_stats,
            )
            padded_state = packed[None]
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
        raw_actions = np.asarray(self._sample(self.model, key, obs, steps))
        return unnormalize_actions(raw_actions, self.stats)


def make_policy_handler(policy: GeoPHLocalPolicy, metadata: dict):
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
            target_center_m = None
            target_radius_m = None
            if all(k in query for k in ('cx', 'cy', 'cz')):
                target_center_m = [float(query['cx'][0]), float(query['cy'][0]), float(query['cz'][0])]
            if 'cr' in query:
                target_radius_m = float(query['cr'][0])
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
                    if data.get('target_center_m') is not None:
                        target_center_m = data['target_center_m']
                    if data.get('target_radius_m') is not None:
                        target_radius_m = float(data['target_radius_m'])
                else:
                    env_rgb, wrist_rgb, state = unpack_infer_payload(body)
                started = perf_counter()
                with inference_lock:
                    actions = policy.predict(
                        env_rgb,
                        wrist_rgb,
                        state,
                        skill=skill,
                        target_center_m=target_center_m,
                        target_radius_m=target_radius_m,
                        num_steps=num_steps,
                        seed=seed,
                    )
                latency = perf_counter() - started
                self._send_json(200, {'actions': actions.tolist(), 'latency_s': round(latency, 5)})
            except Exception as exc:
                logging.exception('GeoPH inference failed')
                self._send_json(400, {'error': str(exc)})

    return PolicyHandler


def serve(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    policy = GeoPHLocalPolicy(
        args.checkpoint,
        args.assets,
        geo_stats_path=args.geo_stats,
        use_geo_adarms=not args.no_geo_adarms,
        use_ph_fm=not args.no_ph_fm,
        num_steps=args.num_steps,
        compilation_cache=args.compilation_cache,
    )
    if args.warmup:
        dummy_env = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_wrist = np.zeros((256, 256, 3), dtype=np.uint8)
        dummy_state = np.zeros((PHYSICAL_DIM,), dtype=np.float32)
        started = perf_counter()
        c_dummy = [0.45, 0.0, 0.55] if policy.use_geo_adarms else None
        r_dummy = 0.036 if policy.use_geo_adarms else None
        policy.predict(dummy_env, dummy_wrist, dummy_state, skill='S', target_center_m=c_dummy, target_radius_m=r_dummy, seed=0)
        logging.info('Warmup inference finished in %.2fs', perf_counter() - started)
    metadata = {
        'checkpoint': str(args.checkpoint),
        'assets': str(args.assets),
        'action_horizon': ACTION_HORIZON,
        'num_steps': args.num_steps,
        'use_geo_adarms': policy.use_geo_adarms,
        'use_ph_fm': policy.use_ph_fm,
    }
    server = ThreadingHTTPServer((args.host, args.port), make_policy_handler(policy, metadata))
    logging.info('Serving GeoPHPi0 policy at http://%s:%d', args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    srv = sub.add_parser('serve', help='Serve a trained Geo-PH-pi0.5 or PH-Only-pi0.5 Orbax EMA checkpoint')
    srv.add_argument('--checkpoint', type=Path, required=True)
    srv.add_argument('--assets', type=Path, required=True)
    srv.add_argument('--geo-stats', type=Path, default=None)
    srv.add_argument('--no-geo-adarms', action='store_true')
    srv.add_argument('--no-ph-fm', action='store_true')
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
