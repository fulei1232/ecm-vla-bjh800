"""Re-run the one G0 wrong-pick with observed versus exact isolation geometry."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from harness.isolate import isolate
from online_perception import OnlinePerceptor, Sam3Client
from pi05_policy import Pi05PolicyClient
import vla_executor as execution


def visible_fruit(executor, slots, target, anchors):
    rgb, depth, _, camera = executor.render_sensors()
    non_targets = execution.build_non_target_slots(
        target, slots, anchors, radius_padding_m=executor.radius_padding_m,
        stem_extension_m=executor.stem_extension_m,
    )
    _, opacity = isolate(rgb, depth, camera, non_targets, depth_kind='z')
    # Segmentation is read here only by the diagnostic and never fed to the policy.
    renderer = executor.env_renderer
    renderer.enable_segmentation_rendering()
    try:
        tags = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    is_geom = tags[..., 1] == int(executor._mj.mjtObj.mjOBJ_GEOM)
    rows = {}
    for slot in slots:
        if not slot['present']:
            continue
        geom = executor.model.geom(f'visual_{slot["id"]}').id
        mask = is_geom & (tags[..., 0] == geom)
        rows[slot['id']] = dict(
            pixels=int(mask.sum()), fully_covered=int((mask & (opacity >= .99)).sum()),
            affected=int((mask & (opacity > 0)).sum()),
        )
    return rows


def run(args, case, scene, mode):
    target = case['target']
    slots = scene['slots']
    perceptor = OnlinePerceptor(Sam3Client(args.sam3_url))
    policy = Pi05PolicyClient(args.policy_url)
    original_builder = execution.build_non_target_slots
    with execution.VlaOrchardExecutor(
        args.repo, args.collection, scene, policy, perceptor=perceptor,
        execute_steps=4, smooth_alpha=.5, max_pick_steps=360, seed=case['seed'],
    ) as executor:
        executor.initial_observation()
        observed = executor._perceived_anchors
        actual = {
            slot['id']: (tuple(executor.data.xpos[executor.model.body(slot['id']).id]),
                         float(slot['diameter_mm']) / 2000)
            for slot in slots if slot['present']
        }
        errors = {
            slot_id: dict(center_error_mm=round(1000 * float(np.linalg.norm(np.asarray(center) - actual[slot_id][0])), 2),
                          radius_error_mm=round(1000 * (radius - actual[slot_id][1]), 2))
            for slot_id, (center, radius) in observed.items() if slot_id in actual
        }
        effective = observed if mode == 'perception' else actual
        pixels = visible_fruit(executor, slots, target, effective)

        def exact_isolation(target_id, layout_slots, _observed, **kwargs):
            return original_builder(target_id, layout_slots, actual, **kwargs)

        if mode == 'perception':
            list(executor.pick(target, cycle=1))
        else:
            # Keep perception and the receipt tracker unchanged. Swap only the mask geometry.
            with patch.object(execution, 'build_non_target_slots', exact_isolation):
                list(executor.pick(target, cycle=1))
        return dict(mode=mode, scene=scene['id'], target=target, seed=case['seed'],
                    perceived_ids=sorted(observed), anchor_errors=errors, pixel_coverage=pixels,
                    trace=asdict(executor.traces[-1]), truth=executor.judge_truth())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'collection', 'prior', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--sam3-url', required=True)
    parser.add_argument('--policy-url', required=True)
    args = parser.parse_args()
    bad = [r for r in map(json.loads, args.prior.read_text().splitlines()) if r['wrong_pick']]
    if len(bad) != 1:
        raise ValueError(f'Expected a single wrong-pick case, found {len(bad)}')
    case = bad[0]
    scenes = json.loads((args.collection / 'scenes.json').read_text())['scenes']
    scene = next(scene for scene in scenes if scene['id'] == case['scene_id'])
    gathered = []
    for mode in ('perception', 'exact_isolation'):
        result = run(args, case, scene, mode)
        gathered.append(result)
        temp = args.out.with_suffix('.pending')
        temp.write_text(json.dumps(gathered, ensure_ascii=False, indent=2) + '\n')
        temp.replace(args.out)
        print(mode, result['truth']['basket'], 'steps', result['trace']['steps'], flush=True)


if __name__ == '__main__':
    main()
