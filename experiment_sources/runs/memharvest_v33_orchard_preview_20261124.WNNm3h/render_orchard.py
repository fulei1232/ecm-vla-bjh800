import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

import demo
from collection_pilot import MANIFEST, OPEN_M, scene_model
from formal_collection import simulate


def add_orchard(spec, ground):
    spec.add_texture(name='orchard_ground', type=mj.mjtTexture.mjTEXTURE_2D,
                     file=str(ground), colorspace=spec.texture('studio_floor').colorspace)
    textures = [''] * int(mj.mjtTextureRole.mjNTEXROLE)
    textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = 'orchard_ground'
    spec.add_material(name='orchard_ground', textures=textures, emission=.80, specular=.015, shininess=.03)
    spec.geom('studio_floor').material = 'orchard_ground'
    sky = spec.texture('sky')
    sky.rgb1 = (.37, .53, .70)
    sky.rgb2 = (.76, .80, .79)
    visual = dict(group=2, contype=0, conaffinity=0, density=0)
    mesh = dict(type=mj.mjtGeom.mjGEOM_MESH, **visual)
    layout = [
        (0.05, [-1.15, .95, 1.95, 2.95]),
        (1.48, [-.85, .25, 1.3, 2.35, 3.4]),
        (2.94, [-.62, .52, 1.65, 2.78, 3.9]),
        (4.45, [.0, 1.17, 2.33, 3.50, 4.67]),
    ]
    rng = np.random.default_rng(312)
    for row, (y, xs) in enumerate(layout):
        for i, x in enumerate(xs):
            tree = spec.worldbody.add_body(name=f'neighbor_{row}_{i}', pos=(x, y + rng.uniform(-.07,.07), -.02),
                                           euler=(rng.uniform(-.04,.04), rng.uniform(-.10,.10), rng.uniform(0,6.28)))
            tree.add_geom(meshname='branch_mesh', material='wood_studio', **mesh)
            tree.add_geom(meshname='leaf_canopy', material='foliage_studio', **mesh)
            if row < 2:
                for j, fruit in enumerate(MANIFEST['apples'][::5]):
                    tree.add_geom(meshname=fruit['id'], material=f'maturity_preview_{j%3}', pos=fruit['position_m'], **mesh)
        if row in (1, 2):
            for x in (-.35, 1.82, 3.99):
                spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, pos=(x,y+.18,.49),
                                        size=(.017,.49,0), rgba=(.42,.32,.20,1), **visual)
            for height in (.54,.86):
                spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=(-.35,y+.18,height,3.99,y+.18,height),
                                        size=(.0017,0,0), rgba=(.35,.32,.27,1), **visual)


def set_view(model, camera, option):
    eye, aim, fov = option['eye'], option['aim'], option['fov']
    forward = np.array(aim) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(right, forward), -forward], axis=1)
    mj.mju_mat2Quat(model.cam_quat[camera], rotation.reshape(-1))
    model.cam_pos[camera] = eye
    model.cam_fovy[camera] = fov


def render(args):
    episode = args.repo / 'data/memharvest_v33_collection_v1_20261124/S0011'
    metadata = json.loads(episode.with_suffix('.json').read_text())
    frozen = json.loads((args.run / 'fixed-trajectories.json').read_text())
    poses = {name: np.array(q) for name, q in frozen['poses'].items()}
    setting = next(s for s in json.loads((args.run/'scenes.json').read_text())['scenes'] if s['id'] == metadata['scene'])
    apples = {a['id']:a for a in MANIFEST['apples']}
    scene_settings = SimpleNamespace(orchard=args.orchard, eg2=args.repo / 'fruit_picking/assets/rm75b_eg2/rm75b_eg2.urdf')
    base, active = scene_model(scene_settings, setting, apples, textures=args.run/'maturity-preview', wrist_housing=True)
    demo.JAW_OPEN = OPEN_M
    pads = [base.geom(f'pad_{side}').id for side in ('left','right')]
    base.geom_friction[pads] *= metadata['pad_friction_scale']
    rng = np.random.default_rng(np.random.SeedSequence([metadata['seed'], len(metadata['prior_failures'])]))
    MANIFEST['apples'] = [fruit for name, fruit in apples.items() if name in active]
    outcome, qpos, low = simulate(base, frozen, poses, metadata['target'], 'S', rng)
    MANIFEST['apples'] = list(apples.values())
    assert outcome['success'] and outcome['basket_confirmed_gt']
    options = json.loads((args.preview/'camera-options.json').read_text())
    with np.load(episode.with_suffix('.npz'), allow_pickle=False) as sample:
        assert all(np.array_equal(low[field], sample[field]) for field in ('state','action','time_s'))
        old_rgb = sample['environment_rgb']
    model, _ = scene_model(scene_settings, setting, apples, textures=args.run/'maturity-preview',
                           wrist_housing=True, edit_spec=lambda spec: add_orchard(spec, args.preview/'orchard-ground.png'))
    assert model.nq == base.nq and model.njnt == base.njnt
    assert all(base.joint(i).name == model.joint(i).name for i in range(model.njnt))
    data = mj.MjData(model)
    environment, wrist = (model.camera(name).id for name in ('environment_rgbd', 'wrist_rgb'))
    if args.camera is None:
        idx = [0, 46, 61, 122, 137]
        option_indices = list(range(len(options)))
    else:
        idx = list(range(len(qpos)))
        option_indices = [args.camera]
    samples = []
    with mj.Renderer(model, height=480, width=640) as env_renderer, mj.Renderer(model, height=256, width=256) as wrist_renderer:
        for option_id in option_indices:
            set_view(model, environment, options[option_id])
            environment_rgb, wrist_rgb = [], []
            for i in idx:
                data.qpos[:] = qpos[i]
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                mj.mj_camlight(model, data)
                env_renderer.update_scene(data, camera=environment)
                environment_rgb.append(env_renderer.render())
                if args.camera is not None:
                    wrist_renderer.update_scene(data, camera=wrist)
                    wrist_rgb.append(wrist_renderer.render())
            samples.append(environment_rgb)
    if args.camera is None:
        np.savez_compressed(args.preview/'camera-grid.npz', original=old_rgb[idx], options=samples, time_s=low['time_s'][idx])
    else:
        np.savez(args.preview/'orchard-preview-frames.npz', environment=samples[0], wrist=wrist_rgb, time_s=low['time_s'])
    print('Exact S0011 state/action/time replay,', len(idx), 'frames per camera configuration', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('repo','orchard','run','preview'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--camera', type=int)
    render(parser.parse_args())
