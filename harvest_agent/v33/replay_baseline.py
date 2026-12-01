"""EXEC-REPLAY: Nearest-neighbor open-loop trajectory replay baseline for Gate G0 & E2.

Indexes the validated S training demonstrations by target 3D center and replays
the nearest demonstration's 10 Hz action sequence through the exact same
executor chunking interface used by pi0.5 VLA.
"""

import json
from pathlib import Path

import numpy as np

from pi05_policy import ACTION_HORIZON, OPEN_M, PHYSICAL_DIM


class ReplayPolicy:
    """Nearest-neighbor trajectory replay implementing the policy interface."""

    def __init__(self, prepared_dir: Path, scenes_path: Path, *,
                 execute_steps: int = 4, rest_pose: np.ndarray | None = None,
                 max_demos: int | None = None):
        self.prepared_dir = Path(prepared_dir)
        self.scenes_path = Path(scenes_path)
        self.execute_steps = int(execute_steps)
        self.rest_pose = np.asarray(rest_pose, dtype=np.float32) if rest_pose is not None else None

        scenes_cfg = json.loads(self.scenes_path.read_text(encoding='utf-8'))
        slot_centers: dict[tuple[str, str], np.ndarray] = {}
        for scene in scenes_cfg['scenes']:
            for slot in scene['slots']:
                slot_centers[(scene['id'], slot['id'])] = np.asarray(slot['center_m'], dtype=np.float64)

        manifest = json.loads((self.prepared_dir / 'validated.json').read_text(encoding='utf-8'))
        s_records = [rec for rec in manifest['records'] if rec['kind'] == 'S']
        if max_demos is not None:
            s_records = s_records[:max_demos]
        if not s_records:
            raise ValueError(f'No S records found in {self.prepared_dir / "validated.json"}')

        self.entries: list[dict] = []
        self._centers: list[np.ndarray] = []
        for rec in s_records:
            key = (rec['scene'], rec['target'])
            if key not in slot_centers:
                continue
            self.entries.append(rec)
            self._centers.append(slot_centers[key])
        self._centers_arr = np.stack(self._centers, axis=0)
        self._cache: dict[str, np.ndarray] = {}

        self._active_actions: np.ndarray | None = None
        self._active_episode: str | None = None
        self._cursor: int = 0
        self._rng = np.random.default_rng(0)

    def _load_actions(self, episode: str) -> np.ndarray:
        if episode not in self._cache:
            motion = np.load(self.prepared_dir / f'{episode}.motion.npy', allow_pickle=False)
            self._cache[episode] = np.asarray(motion[:, 1, :PHYSICAL_DIM], dtype=np.float32)
        return self._cache[episode]

    def select_nearest(self, target_center_m: tuple[float, float, float] | np.ndarray,
                       *, exclude_scene: str | None = None, seed: int = 0) -> dict:
        query = np.asarray(target_center_m, dtype=np.float64)
        dists = np.linalg.norm(self._centers_arr - query[None, :], axis=1)
        if exclude_scene is not None:
            mask = np.array([e['scene'] != exclude_scene for e in self.entries], dtype=bool)
            if mask.any():
                dists = np.where(mask, dists, np.inf)
        min_dist = float(np.min(dists))
        tied = np.flatnonzero(np.isclose(dists, min_dist, atol=1e-6))
        rng = np.random.default_rng(seed)
        chosen = int(rng.choice(tied))
        return self.entries[chosen]

    def start_episode(self, *, target: str | None = None,
                      target_center_m: tuple[float, float, float] | np.ndarray | None = None,
                      scene: str | None = None, exclude_same_scene: bool = False, seed: int = 0):
        if target_center_m is None:
            raise ValueError('ReplayPolicy requires target_center_m to find nearest demonstration')
        rec = self.select_nearest(
            target_center_m,
            exclude_scene=scene if exclude_same_scene else None,
            seed=seed,
        )
        self._active_episode = rec['episode']
        self._active_actions = self._load_actions(rec['episode'])
        self._cursor = 0

    def predict(self, env_rgb_256: np.ndarray, wrist_rgb_256: np.ndarray, state_8: np.ndarray,
                skill: str = 'S', *, num_steps: int | None = None, seed: int = 0) -> np.ndarray:
        if skill == 'R':
            target_arm = self.rest_pose if self.rest_pose is not None else np.asarray(state_8[:7], dtype=np.float32)
            curr = np.asarray(state_8[:7], dtype=np.float32)
            chunk = np.zeros((ACTION_HORIZON, PHYSICAL_DIM), dtype=np.float32)
            for k in range(ACTION_HORIZON):
                alpha = min(1.0, (k + 1) / 10.0)
                chunk[k, :7] = curr + alpha * (target_arm - curr)
                chunk[k, 7] = 1.0  # fully open gripper
            return chunk

        if self._active_actions is None:
            raise RuntimeError('Call start_episode(target_center_m=...) before predict(skill="S")')
        actions = self._active_actions
        idx = np.minimum(self._cursor + np.arange(ACTION_HORIZON), len(actions) - 1)
        chunk = actions[idx].copy()
        self._cursor = min(self._cursor + self.execute_steps, len(actions) - 1)
        return chunk
