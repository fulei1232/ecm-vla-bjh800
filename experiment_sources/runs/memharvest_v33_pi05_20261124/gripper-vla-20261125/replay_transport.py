"""Replay identical failed VLA transport prefixes to isolate hardware changes."""

import json
from pathlib import Path
import numpy as np
from vla_executor import VlaOrchardExecutor


repo = Path('/media/fulei/fuleivla/ecm_vla')
out = repo / 'runs/memharvest_v33_pi05_20261124/gripper-vla-20261125'
collection = repo / 'runs/memharvest_v33_collection_v2_20261124'
scenes = {s['id']: s for s in json.loads((collection / 'scenes.json').read_text())['scenes']}
results = []
for scene, target, seed in json.loads((out / 'cases.json').read_text()):
    trace_file = out / f'nominal-stock/trace-{seed}.json'
    if not trace_file.exists():
        continue
    prefix = []
    for row in json.loads(trace_file.read_text()):
        if row['skill'] != 'S':
            break
        prefix.append(row)
    for design in ('stock', 'friction', 'wide', 'wide_friction'):
        with VlaOrchardExecutor(repo, collection, scenes[scene], None, gripper_design=design) as robot:
            index = robot.interaction.targets.index(target)
            target_body = robot.model.body(target).id
            observed = []
            for row in prefix:
                robot._step_physics(np.asarray(row['arm_cmd']), row['jaw_cmd'])
                observed.append(dict(t=float(robot.data.time), pads=robot.interaction.normals[index].tolist(),
                                     attached=bool(robot.data.eq_active[robot.interaction.welds[index]])))
            truth = robot.judge_truth()
            held = min(observed[-1]['pads']) > .15
            detached = target in truth['detached']
            result = dict(scene=scene, target=target, seed=seed, design=design, steps=len(prefix),
                          detached=detached, still_held=held, final_pads=observed[-1]['pads'],
                          truth=truth, fruit_xyz=robot.data.xpos[target_body].tolist())
            results.append(result)
            print(json.dumps(result), flush=True)
(out / 'same-action-transport.json').write_text(json.dumps(results, indent=2))
