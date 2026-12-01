"""Step 8 closed-loop rehearsal runner: Perception + Multimodal VLM + Harness + pi0.5 VLA."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from harness.compiler import Compiler, QwenBackend
from harness.memory import Journal, Memory
from harness.runtime import Harness
from online_perception import OnlinePerceptor, Sam3Client
from pi05_policy import DEFAULT_RADIUS_PADDING_MM, DEFAULT_STEM_EXTENSION_MM, Pi05PolicyClient
from receipts import ReceiptThresholds
from replay_baseline import ReplayPolicy
from vla_executor import VlaOrchardExecutor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/media/fulei/fuleivla/ecm_vla'))
    parser.add_argument('--collection', type=Path,
                        default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_collection_v2_20261124'))
    parser.add_argument('--scenes', type=Path,
                        default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_collection_v2_20261124/scenes.json'))
    parser.add_argument('--prepared', type=Path,
                        default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/prepared'))
    parser.add_argument('--model', type=Path,
                        default=Path('/media/fulei/fuleivla/ecm_vla/cache/memharvest_v33/weights/Qwen3-VL-4B-Instruct'))
    parser.add_argument('--vlm-memory-fraction', type=float, default=0.35)
    parser.add_argument('--vlm-max-images', type=int, default=8)
    parser.add_argument('--executor-mode', choices=('vla', 'replay'), default='vla')
    parser.add_argument('--policy-url', help='HTTP base URL of Pi05PolicyServer')
    parser.add_argument('--anchor-source', choices=('perception', 'perturbed', 'nominal'), default='perception')
    parser.add_argument('--sam3-url', help='HTTP base URL of SAM3 server')
    parser.add_argument('--anchor-noise-mm', type=float, default=5.0)
    parser.add_argument('--scene', required=True, help='Scene ID from scenes.json, e.g. L1-A')
    parser.add_argument('--instruction', required=True, help='Natural-language picking instruction')
    parser.add_argument('--seed', type=int, default=5200000)
    parser.add_argument('--execute-steps', type=int, default=4)
    parser.add_argument('--smooth-alpha', type=float, default=0.5)
    parser.add_argument('--max-pick-steps', type=int, default=360)
    parser.add_argument('--radius-padding-mm', type=float, default=DEFAULT_RADIUS_PADDING_MM)
    parser.add_argument('--stem-extension-mm', type=float, default=DEFAULT_STEM_EXTENSION_MM)
    parser.add_argument('--thresholds', type=Path)
    parser.add_argument('--safe-home-fallback', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding='utf-8'))['scenes']
    setting = next((s for s in scenes if s['id'] == args.scene), None)
    if setting is None:
        parser.error(f'Unknown scene: {args.scene}')

    if args.executor_mode == 'vla':
        if not args.policy_url:
            parser.error('--policy-url is required when --executor-mode=vla')
        policy = Pi05PolicyClient(args.policy_url)
    else:
        policy = ReplayPolicy(args.prepared, args.scenes, execute_steps=args.execute_steps)

    perceptor = None
    anchor_override = None
    if args.anchor_source == 'perception':
        if not args.sam3_url:
            parser.error('--sam3-url is required when --anchor-source=perception')
        perceptor = OnlinePerceptor(Sam3Client(args.sam3_url))
    else:
        rng = np.random.default_rng(args.seed)
        noise_m = (args.anchor_noise_mm / 1000.0) if args.anchor_source == 'perturbed' else 0.0
        anchor_override = {}
        for s in setting['slots']:
            if not s.get('present', True):
                continue
            c = np.asarray(s['center_m'], dtype=float)
            if noise_m > 0:
                c = c + rng.normal(0.0, noise_m, size=3)
            anchor_override[s['id']] = (tuple(c.tolist()), float(s.get('diameter_mm', 62.0)) / 2000.0)

    args.out.mkdir(parents=True, exist_ok=True)
    thresholds = ReceiptThresholds.load(args.thresholds) if args.thresholds else ReceiptThresholds()
    compiler = Compiler(QwenBackend(args.model, memory_fraction=args.vlm_memory_fraction,
                                    max_images=args.vlm_max_images))
    journal = Journal(args.out / 'events.jsonl')
    started = perf_counter()
    try:
        with VlaOrchardExecutor(
            args.repo,
            args.collection,
            setting,
            policy,
            perceptor=perceptor,
            thresholds=thresholds,
            execute_steps=args.execute_steps,
            smooth_alpha=args.smooth_alpha,
            max_pick_steps=args.max_pick_steps,
            radius_padding_mm=args.radius_padding_mm,
            stem_extension_mm=args.stem_extension_mm,
            seed=args.seed,
            safe_home_fallback=args.safe_home_fallback,
            anchor_override=anchor_override,
            evidence_dir=args.out / 'evidence',
        ) as executor:
            harness = Harness(compiler, executor, journal)
            report = harness.run(args.instruction)
            truth = executor.judge_truth()
            traces = [t.__dict__ for t in executor.traces]
    finally:
        journal.close()

    assert Memory.replay(args.out / 'events.jsonl') == harness.memory.nodes
    result = dict(
        executor_mode=args.executor_mode,
        anchor_source=args.anchor_source,
        scene=args.scene,
        seed=args.seed,
        instruction=args.instruction,
        elapsed_s=round(perf_counter() - started, 2),
        report=report,
        judge=truth,
        traces=traces,
        vlm_calls=compiler.calls,
    )
    (args.out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(report=report, judge=truth, elapsed_s=result['elapsed_s']),
                     ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
