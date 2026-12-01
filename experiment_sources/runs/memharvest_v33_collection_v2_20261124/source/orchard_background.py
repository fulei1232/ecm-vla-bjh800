"""Static orchard rows and calibrated fixed views for the collection scenes."""

import mujoco as mj
import numpy as np


def add_orchard(spec, ground, fruit_assets):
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
                for j, fruit in enumerate(fruit_assets[::5]):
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
