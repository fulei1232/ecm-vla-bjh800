"""Single-GPU per-module wall-clock latency audit (SAM3, isolate.py, pi0.5 VLA, Qwen3-VL-4B)."""
import json
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

REPO = Path('/media/fulei/fuleivla/ecm_vla')
COLL = REPO / 'runs/memharvest_v33_collection_v2_20261124'
BASE = REPO / 'runs/memharvest_v33_harness_recovery_20261126'
for p in reversed((
    BASE / 'source-v3',
    BASE / 'source-v3/runtime',
    COLL / 'source',
    REPO / 'harvest_agent/v33',
    REPO / 'cache/memharvest_v33/simulation/mujoco_orchard',
    REPO / 'cache/memharvest_v33/simulation/venv/lib/python3.12/site-packages',
)):
    sys.path.insert(0, str(p))

from generalize import setting_for
from harness.isolate import isolate
from online_perception import OnlinePerceptor, Sam3Client
from pi05_policy import Pi05PolicyClient, resized_environment
from vla_executor import VlaOrchardExecutor, build_non_target_slots


def stats_ms(vals):
    arr = np.asarray(vals, dtype=float) * 1000.0
    return dict(
        n=int(len(arr)),
        mean_ms=round(float(arr.mean()), 2),
        std_ms=round(float(arr.std()), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
    )


def main():
    plan = json.loads((REPO / 'runs/memharvest_v33_dagger_ft20k_20261126/interim-6000-20261126/plan.json').read_text())
    scenes = {s['id']: s for s in json.loads((COLL / 'scenes.json').read_text())['scenes']}
    case = plan[0]
    setting = setting_for(case, scenes)
    sam3 = Sam3Client('http://127.0.0.1:23851')
    perceptor = OnlinePerceptor(sam3, use_dynamic_ids=True)

    sam3_times = []
    iso_times = []
    render_times = []

    with VlaOrchardExecutor(REPO, COLL, setting, None, perceptor=perceptor, seed=case['seed'], gripper_design='cradle') as ex:
        # Warmup + 10x SAM3 full RGB-D scan
        ex.initial_observation()
        for _ in range(10):
            t0 = perf_counter()
            ex.scan()
            sam3_times.append(perf_counter() - t0)

        env_rgb, env_depth, wrist_rgb, cam = ex.render_sensors()
        non_targets = build_non_target_slots(case['reference_dynamic_id'], setting['slots'], ex._perceived_anchors)
        for _ in range(50):
            t0 = perf_counter()
            env_rgb, env_depth, wrist_rgb, cam = ex.render_sensors()
            render_times.append(perf_counter() - t0)
            t1 = perf_counter()
            isolated, _ = isolate(env_rgb, env_depth, cam, non_targets, depth_kind='z')
            env_256 = resized_environment(isolated)
            iso_times.append(perf_counter() - t1)

    # Also aggregate VLA policy latency from an already-running or local server if port 23857 is up,
    # plus extract real Qwen3-VL-4B compile & diagnosis latencies from scratch20k-v3-18 results.
    vlm_diag_ms = []
    for rpath in sorted((BASE / 'scratch20k-v3-18/20000').glob('*/result.json')):
        d = json.loads(rpath.read_text())
        for ev in d.get('recovery_log', []):
            if ev.get('kind') == 'vlm_diagnosis' and ev.get('latency_s'):
                vlm_diag_ms.append(float(ev['latency_s']) * 1000.0)
        for c in d.get('vlm_calls', []):
            if isinstance(c, dict) and c.get('latency_s'):
                vlm_diag_ms.append(float(c['latency_s']) * 1000.0)

    out = dict(
        sam3_scan=stats_ms(sam3_times),
        mujoco_render=stats_ms(render_times),
        isolate_and_resize=stats_ms(iso_times),
    )
    if vlm_diag_ms:
        arr = np.asarray(vlm_diag_ms, dtype=float)
        out['vlm_qwen3_4b_observed'] = dict(
            n=int(len(arr)), mean_ms=round(float(arr.mean()), 2),
            p50_ms=round(float(np.percentile(arr, 50)), 2),
            p95_ms=round(float(np.percentile(arr, 95)), 2),
        )
    out_path = BASE / 'latency-audit-partial.json'
    out_path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
