"""Measure release clearance on frozen mechanical grasps in MuJoCo."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys

import mujoco as mj
import numpy as np

import demo
from collection_pilot import MANIFEST, OPEN_M, scene_model
from interaction import OrchardInteraction
from orchard_background import add_orchard
import place_low
from protected_placement import basket_load, floor_placement
from receipts import ReceiptThresholds
from scan import BASKET, HALF, REST, evaluate
from vla_executor import VlaOrchardExecutor


class Completed(Exception):
    pass


def run(repo, coll, config, frozen, poses, apples, scene, target):
    args = SimpleNamespace(orchard=repo / 'cache/memharvest_v33/simulation/mujoco_orchard',
                           eg2=repo / 'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
    MANIFEST['apples'] = list(apples.values())
    model, active = scene_model(
        args, config[scene], apples, textures=coll / 'maturity-preview', wrist_housing=True,
        edit_spec=lambda spec: add_orchard(spec, coll / 'orchard-ground.png', list(apples.values())),
    )
    MANIFEST['apples'] = [fruit for identity, fruit in apples.items() if identity in active]

    def handoff(model, data, trial, advance, jaw_open):
        robot = SimpleNamespace(
            model=model, data=data, _mj=mj, BASKET=BASKET, HALF=HALF, REST=REST, tcp_site=trial.site,
            thresholds=ReceiptThresholds(), arm=trial.arm, jaws=trial.jaw,
            act_arm=trial.act_arm, act_jaws=trial.act_jaw, interaction=trial.interaction,
            interpolate_substeps=True, substeps_per_step=round(.1 / model.opt.timestep),
        )
        release_heights = []

        def traced_step(q, jaw):
            if jaw > trial.close + .0002:
                release_heights.append(float(data.xpos[trial.apple, 2]))
            VlaOrchardExecutor._step_physics(robot, q, jaw)

        robot._step_physics = traced_step
        outcome, details = floor_placement(robot, trial.close, basket_load(robot))
        landed = data.xpos[trial.apple].copy()
        drop = release_heights[0] - min(release_heights) if release_heights else None
        print(json.dumps(dict(
            scene=scene, target=target, outcome=outcome, evidence=details,
            in_basket=bool(np.all(np.abs(landed[:2] - BASKET[:2]) < HALF) and .46 < landed[2] < .565),
            post_open_descent_mm=round(1000 * drop, 2) if drop is not None else None,
        )), flush=True)
        raise Completed

    try:
        with patch.object(place_low, 'place_low', handoff):
            evaluate(model, frozen['item_paths'][target], frozen['transit_routes'][target],
                     poses, demo.Pick, OrchardInteraction, OPEN_M)
    except Completed:
        return


repo, coll = map(Path, sys.argv[1:])
config = {scene['id']: scene for scene in json.loads((coll / 'scenes.json').read_text())['scenes']}
frozen = json.loads((coll / 'fixed-trajectories.json').read_text())
poses = {name: np.array(pose) for name, pose in frozen['poses'].items()}
apples = {fruit['id']: fruit for fruit in MANIFEST['apples']}
demo.JAW_OPEN = OPEN_M
for scene, target in [('L1-A', 'Apple_001'), ('L3-A', 'Apple_005'), ('L2-A', 'Apple_010')]:
    run(repo, coll, config, frozen, poses, apples, scene, target)
