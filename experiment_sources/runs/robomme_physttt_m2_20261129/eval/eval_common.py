"""Shared fixed protocol; no simulator/JAX imports in the queue controller."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path("/media/fulei/fuleivla/ecm_vla/runs/robomme_physttt_m2_20261129")
EVAL = ROOT / "eval"
POLICY = Path("/media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning")
SIM = POLICY / "third_party/robomme_benchmark"
SIM_PY = Path("/media/fulei/fuleivla/robomme_benchmark/.venv/bin/python")
TASKS = ("VideoUnmask", "ButtonUnmask", "VideoUnmaskSwap", "BinFill", "PickHighlight", "MoveCube")
CATEGORIES = {**dict.fromkeys(TASKS[:3], "Permanence"), "BinFill": "Counting",
              "PickHighlight": "Reference", "MoveCube": "Imitation"}
SEED, MAX_STEPS = 7, 1300
VALID = {"success", "fail", "timeout"}

def inside_eval(path):
    path = Path(path).resolve()
    if not path.is_relative_to(EVAL.resolve()):
        raise ValueError(f"Write outside eval refused: {path}")
    return path

def atomic_json(path, value):
    path = inside_eval(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class BurstOcclusion:
    """P(start | eligible)=prob, duration uniform 2..4; at least one clean gap.
    Schedule depends only on task, episode, seed and execution frame, never policy.
    Demonstration frames have negative execution indices and remain clean.
    """
    def __init__(self, task, episode_id, mode="none", prob=.30, length=MAX_STEPS+2):
        if task not in TASKS or not 0 <= episode_id < 20 or mode not in {"none", "burst"}:
            raise ValueError("Invalid official cohort/occlusion mode")
        if not 0 <= prob <= 1:
            raise ValueError("Occlusion probability outside [0,1]")
        digest = hashlib.sha256(f"m2-occ-v1:{SEED}:{task}:{episode_id}".encode()).digest()
        self.seed = int.from_bytes(digest[:8], "little")
        rng = np.random.default_rng(self.seed)
        self.schedule = [None] * length
        if mode == "burst":
            t = 0
            while t < length:
                if rng.random() < prob:
                    duration = int(rng.integers(2, 5))
                    if rng.random() < .5:
                        rect = (0, 0, 256, 256)
                    else:
                        h, w = map(int, rng.integers(160, 257, size=2))
                        y, x = int(rng.integers(257-h)), int(rng.integers(257-w))
                        rect = (y, x, h, w)
                    for k in range(t, min(length, t+duration)):
                        self.schedule[k] = rect
                    t += duration + 1
                else:
                    t += 1
        self.digest = hashlib.sha256(json.dumps(self.schedule).encode()).hexdigest()

    def mask(self, step):
        mask = np.zeros((256,256), dtype=bool)
        if step < 0:
            return mask
        if step >= len(self.schedule):
            raise ValueError("Execution frame exceeds sealed occlusion schedule")
        rect = self.schedule[step]
        if rect is not None:
            y,x,h,w = rect
            mask[y:y+h, x:x+w] = True
        return mask

    def apply(self, front, wrist, step):
        front, wrist = np.asarray(front), np.asarray(wrist)
        if front.shape != (256,256,3) or wrist.shape != front.shape:
            raise ValueError("Expected official 256x256 RGB cameras")
        mask = self.mask(step)
        a, b = front.copy(), wrist.copy()
        a[mask] = 0
        b[mask] = 0
        return a, b, bool(mask.any())
