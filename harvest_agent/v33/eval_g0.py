"""Gate G0 single-fruit closed-loop evaluator and checkpoint trend comparison.

Implements memharvest_v3_3.md Section 9.1 (Gate G0) and Section 9.6 (Wilson 95%
CIs, validation seeds starting at 5200000, per-slot & per-color stratification).
"""

import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from online_perception import OnlinePerceptor, Sam3Client
from pi05_policy import DEFAULT_RADIUS_PADDING_MM, DEFAULT_STEM_EXTENSION_MM, Pi05PolicyClient
from receipts import ReceiptThresholds
from replay_baseline import ReplayPolicy
from vla_executor import VlaOrchardExecutor


VALIDATION_SEED_BASE = 5200000
COLOR_LABELS = {0: '青', 1: '半熟', 2: '熟红'}

G0_MAX_WRONG_PICK = 0.02
G0_MIN_BASKET_RATE = 0.75
G0_MIN_WORST_SLOT = 0.50
G0_MIN_REPLAY_MARGIN = 0.20


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def jitter_scene(scene: dict, rng: np.random.Generator, position_jitter_m: float) -> dict:
    """Return a copy of a scene with optional bounded 3D position jitter per fruit."""
    out = deepcopy(scene)
    if position_jitter_m <= 0:
        return out
    for slot in out['slots']:
        slot.setdefault('nominal_center_m', list(slot['center_m']))
        delta = rng.uniform(-position_jitter_m, position_jitter_m, size=3)
        while float(np.linalg.norm(delta)) > position_jitter_m:
            delta = rng.uniform(-position_jitter_m, position_jitter_m, size=3)
        slot['center_m'] = (np.asarray(slot['center_m'], dtype=float) + delta).tolist()
    return out


def plan_g0_trials(scenes: list[dict], *, trials_per_slot: int = 20,
                   seed_base: int = VALIDATION_SEED_BASE,
                   limit_trials: int | None = None) -> list[dict]:
    """Build deterministic validation trial list across all present layout-slot pairs."""
    pairs = []
    seen_layout_slot = set()
    for scene in scenes:
        for slot in scene['slots']:
            if not slot.get('present', True):
                continue
            key = (scene['layout'], slot['id'])
            if key not in seen_layout_slot:
                seen_layout_slot.add(key)
                pairs.append((scene, slot['id']))
    # Use variant-A full scenes for each unique (layout, slot) pair, cycling across variants if needed.
    by_layout_slot = defaultdict(list)
    for scene in scenes:
        for slot in scene['slots']:
            if slot.get('present', True):
                by_layout_slot[(scene['layout'], slot['id'])].append(scene)

    trials = []
    idx = 0
    for (layout, slot_id) in sorted(by_layout_slot):
        candidates = by_layout_slot[(layout, slot_id)]
        for rep in range(trials_per_slot):
            scene = candidates[rep % len(candidates)]
            trials.append(dict(
                trial_index=idx,
                seed=seed_base + idx,
                layout=layout,
                scene_id=scene['id'],
                target=slot_id,
                slot_key=f'L{layout}:{slot_id}',
                scene=scene,
            ))
            idx += 1
    if limit_trials is not None:
        trials = trials[:limit_trials]
    return trials


def summarize_g0(records: list[dict], *, replay_summary: dict | None = None) -> dict:
    total = len(records)
    delivered = sum(1 for r in records if r['target_in_basket'])
    wrong = sum(1 for r in records if r['wrong_pick'])
    collateral = sum(1 for r in records if r['collateral_drop'])
    timed_out = sum(1 for r in records if r['timed_out'])

    basket_rate = delivered / total if total else 0.0
    wrong_rate = wrong / total if total else 0.0

    by_slot = defaultdict(list)
    by_color = defaultdict(list)
    for r in records:
        by_slot[r['slot_key']].append(r)
        by_color[r['color']].append(r)

    slot_stats = {}
    for key, rows in sorted(by_slot.items()):
        n = len(rows)
        ok = sum(1 for r in rows if r['target_in_basket'])
        wp = sum(1 for r in rows if r['wrong_pick'])
        slot_stats[key] = dict(
            trials=n,
            basket_rate=round(ok / n, 4),
            basket_ci95=list(wilson_ci(ok, n)),
            wrong_pick_rate=round(wp / n, 4),
        )

    color_stats = {}
    for color, rows in sorted(by_color.items()):
        n = len(rows)
        ok = sum(1 for r in rows if r['target_in_basket'])
        color_stats[color] = dict(
            trials=n,
            basket_rate=round(ok / n, 4),
            basket_ci95=list(wilson_ci(ok, n)),
        )

    worst_slot_key, worst_slot_rate = min(
        ((k, v['basket_rate']) for k, v in slot_stats.items()),
        key=lambda item: item[1],
        default=('none', 0.0),
    )

    margin_vs_replay = None
    replay_rate = None
    if replay_summary is not None:
        replay_rate = float(replay_summary['single_pick_basket_rate'])
        margin_vs_replay = round(basket_rate - replay_rate, 4)

    checks = dict(
        wrong_pick_ok=wrong_rate <= G0_MAX_WRONG_PICK,
        basket_rate_ok=basket_rate >= G0_MIN_BASKET_RATE,
        worst_slot_ok=worst_slot_rate >= G0_MIN_WORST_SLOT,
        replay_margin_ok=(margin_vs_replay >= G0_MIN_REPLAY_MARGIN) if margin_vs_replay is not None else None,
    )
    gate_passed = bool(checks['wrong_pick_ok'] and checks['basket_rate_ok'] and checks['worst_slot_ok'])

    return dict(
        total_trials=total,
        single_pick_basket_rate=round(basket_rate, 4),
        single_pick_basket_ci95=list(wilson_ci(delivered, total)),
        wrong_pick_rate=round(wrong_rate, 4),
        wrong_pick_ci95=list(wilson_ci(wrong, total)),
        collateral_drop_rate=round(collateral / total, 4) if total else 0.0,
        timeout_rate=round(timed_out / total, 4) if total else 0.0,
        worst_slot=worst_slot_key,
        worst_slot_basket_rate=round(worst_slot_rate, 4),
        replay_basket_rate=replay_rate,
        margin_vs_replay=margin_vs_replay,
        checks=checks,
        gate_g0_passed=gate_passed,
        by_slot=slot_stats,
        by_color=color_stats,
    )


def run_eval(args):
    scenes_cfg = json.loads(args.scenes.read_text(encoding='utf-8'))
    trials = plan_g0_trials(
        scenes_cfg['scenes'],
        trials_per_slot=args.trials_per_slot,
        seed_base=args.seed_base,
        limit_trials=args.limit_trials,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    trials_path = args.out / 'trials.jsonl'

    if args.mode == 'vla':
        if not args.policy_url:
            raise ValueError('--policy-url is required for --mode vla')
        policy = Pi05PolicyClient(args.policy_url)
        policy_meta = policy.health()
    else:
        policy = ReplayPolicy(args.prepared, args.scenes, execute_steps=args.execute_steps)
        policy_meta = {'mode': 'EXEC-REPLAY', 'prepared': str(args.prepared)}

    perceptor = None
    if args.anchor_source == 'perception':
        if not args.sam3_url:
            raise ValueError('--sam3-url is required for --anchor-source perception')
        perceptor = OnlinePerceptor(Sam3Client(args.sam3_url))

    thresholds = ReceiptThresholds.load(args.thresholds) if args.thresholds else ReceiptThresholds()
    replay_summary = json.loads(args.replay_summary.read_text(encoding='utf-8')) if args.replay_summary else None

    records = []
    with trials_path.open('w', encoding='utf-8') as log_file:
        for trial in trials:
            started = perf_counter()
            rng = np.random.default_rng(trial['seed'])
            setting = jitter_scene(trial['scene'], rng, args.position_jitter_m)
            target = trial['target']
            slot_info = next(s for s in setting['slots'] if s['id'] == target)
            color = slot_info.get('color', COLOR_LABELS.get(slot_info.get('ripeness_score', 1), 'unknown'))

            anchor_override = None
            if args.anchor_source in ('perturbed', 'nominal'):
                noise_m = (args.anchor_noise_mm / 1000.0) if args.anchor_source == 'perturbed' else 0.0
                anchor_override = {}
                for s in setting['slots']:
                    if not s.get('present', True):
                        continue
                    c = np.asarray(s['center_m'], dtype=float)
                    if noise_m > 0:
                        c = c + rng.normal(0.0, noise_m, size=3)
                    anchor_override[s['id']] = (tuple(c.tolist()), float(s.get('diameter_mm', 62.0)) / 2000.0)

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
                seed=trial['seed'],
                anchor_override=anchor_override,
            ) as executor:
                executor.initial_observation()
                events = list(executor.pick(target, cycle=1))
                truth = executor.judge_truth()
                trace = executor.traces[-1]

            basket_set = set(truth['basket'])
            detached_set = set(truth['detached'])
            row = dict(
                trial_index=trial['trial_index'],
                seed=trial['seed'],
                layout=trial['layout'],
                scene_id=trial['scene_id'],
                target=target,
                slot_key=trial['slot_key'],
                color=color,
                target_in_basket=target in basket_set,
                wrong_pick=bool(basket_set - {target}),
                collateral_drop=bool(detached_set - {target}),
                timed_out=trace.timed_out,
                steps=trace.steps,
                home_steps=trace.home_steps,
                hold_confirmed=trace.hold_confirmed,
                hold_lost=trace.hold_lost,
                released_in_basket=trace.released_in_basket,
                truth=truth,
                elapsed_s=round(perf_counter() - started, 2),
                event_types=[e['type'] for e in events],
            )
            records.append(row)
            log_file.write(json.dumps(row, ensure_ascii=False) + '\n')
            log_file.flush()
            print(
                f"[{len(records)}/{len(trials)}] {trial['slot_key']} ({trial['scene_id']}) "
                f"basket={row['target_in_basket']} wrong={row['wrong_pick']} "
                f"steps={row['steps']} ({row['elapsed_s']}s)",
                flush=True,
            )

    summary = summarize_g0(records, replay_summary=replay_summary)
    summary['mode'] = args.mode
    summary['gripper_design'] = executor.gripper_design if records else None
    summary['anchor_source'] = args.anchor_source
    summary['position_jitter_m'] = args.position_jitter_m
    summary['policy'] = policy_meta
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('by_slot', 'by_color')},
                     ensure_ascii=False, indent=2), flush=True)
    return 0 if summary['gate_g0_passed'] else 1


def compare_runs(args):
    replay = json.loads(args.replay.read_text(encoding='utf-8')) if args.replay else None
    rows = []
    for path in args.summaries:
        data = json.loads(path.read_text(encoding='utf-8'))
        margin = round(data['single_pick_basket_rate'] - replay['single_pick_basket_rate'], 4) if replay else data.get('margin_vs_replay')
        rows.append(dict(
            name=path.parent.name,
            trials=data['total_trials'],
            basket_rate=data['single_pick_basket_rate'],
            ci95=data['single_pick_basket_ci95'],
            wrong_pick_rate=data['wrong_pick_rate'],
            worst_slot=f"{data['worst_slot']} ({data['worst_slot_basket_rate']})",
            margin_vs_replay=margin,
            gate_g0_passed=data['gate_g0_passed'],
        ))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    ev = sub.add_parser('run', help='Run Gate G0 evaluation for VLA or EXEC-REPLAY')
    ev.add_argument('--mode', choices=('vla', 'replay'), required=True)
    ev.add_argument('--repo', type=Path, default=Path('/media/fulei/fuleivla/ecm_vla'))
    ev.add_argument('--collection', type=Path,
                    default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_collection_v2_20261124'))
    ev.add_argument('--scenes', type=Path,
                    default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_collection_v2_20261124/scenes.json'))
    ev.add_argument('--prepared', type=Path,
                    default=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/prepared'))
    ev.add_argument('--policy-url', help='HTTP base URL of Pi05PolicyServer (for --mode vla)')
    ev.add_argument('--anchor-source', choices=('perception', 'perturbed', 'nominal'), default='perception')
    ev.add_argument('--sam3-url', help='HTTP base URL of SAM3 server (for --anchor-source perception)')
    ev.add_argument('--anchor-noise-mm', type=float, default=5.0)
    ev.add_argument('--position-jitter-m', type=float, default=0.0)
    ev.add_argument('--trials-per-slot', type=int, default=20)
    ev.add_argument('--limit-trials', type=int)
    ev.add_argument('--seed-base', type=int, default=VALIDATION_SEED_BASE)
    ev.add_argument('--execute-steps', type=int, default=4)
    ev.add_argument('--smooth-alpha', type=float, default=0.5)
    ev.add_argument('--max-pick-steps', type=int, default=600)
    ev.add_argument('--radius-padding-mm', type=float, default=DEFAULT_RADIUS_PADDING_MM)
    ev.add_argument('--stem-extension-mm', type=float, default=DEFAULT_STEM_EXTENSION_MM)
    ev.add_argument('--thresholds', type=Path)
    ev.add_argument('--replay-summary', type=Path)
    ev.add_argument('--out', type=Path, required=True)

    cmp_p = sub.add_parser('compare', help='Compare multiple G0 summaries (e.g. 10k/20k/30k) against EXEC-REPLAY')
    cmp_p.add_argument('summaries', nargs='+', type=Path)
    cmp_p.add_argument('--replay', type=Path)

    args = parser.parse_args()
    if args.command == 'run':
        return run_eval(args)
    return compare_runs(args)


if __name__ == '__main__':
    raise SystemExit(main())
