"""v3.3 scene changes applied to an upstream MuJoCo orchard spec in memory."""

from xml.etree import ElementTree

import mujoco as mj
import numpy as np


def install_eg2(spec, urdf):
    robot = ElementTree.parse(urdf).getroot()
    mount = robot.find("joint[@name='eg2_mount']/origin")
    if mount is None or tuple(map(float, mount.attrib['xyz'].split())) != (0, 0, 0):
        raise ValueError('Unexpected EG2 flange mount')
    base = robot.find("link[@name='eg2_base']")
    housing_file = base.find('collision/geometry/mesh').attrib['filename']
    tcp_z = float(robot.find("joint[@name='tcp_joint']/origin").attrib['xyz'].split()[2])
    gripper = spec.body('omnipicker_proxy')
    gripper.pos = (0, 0, tcp_z)
    for geom in list(gripper.geoms):
        spec.delete(geom)
    # The original TCP frame uses +Y forward. The URDF flange uses +Z forward.
    flange_to_tcp = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    flange_quat = (2**-0.5, -2**-0.5, 0, 0)
    spec.add_mesh(name='eg2_housing', file=str((urdf.parent / housing_file).resolve()))
    gripper.add_geom(name='gripper_eg2', type=mj.mjtGeom.mjGEOM_MESH, meshname='eg2_housing',
                     pos=(0, -tcp_z, 0), quat=flange_quat, contype=1, conaffinity=15,
                     rgba=(0.75, 0.75, 0.75, 1))

    def inertial(body, link, offset=(0, 0, 0)):
        node = link.find('inertial')
        origin = np.fromstring(node.find('origin').attrib['xyz'], sep=' ')
        entries = node.find('inertia').attrib
        xx, yy, zz, xy, xz, yz = (float(entries[f'i{axis}']) for axis in ('xx', 'yy', 'zz', 'xy', 'xz', 'yz'))
        tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        moments, axes = np.linalg.eigh(flange_to_tcp @ tensor @ flange_to_tcp.T)
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        orient = np.empty(4)
        mj.mju_mat2Quat(orient, axes.ravel())
        body.mass = float(node.find('mass').attrib['value'])
        body.ipos = flange_to_tcp @ origin + offset
        body.iquat = orient
        body.inertia = moments
        body.explicitinertial = True

    inertial(gripper, base, (0, -tcp_z, 0))
    for sim_side, urdf_side in (('left', 'right'), ('right', 'left')):
        body = spec.body(f'finger_{sim_side}')
        finger = robot.find(f"link[@name='{urdf_side}_finger']")
        slide = robot.find(f"joint[@name='{urdf_side}_finger_joint']")
        body.pos = flange_to_tcp @ np.fromstring(slide.find('origin').attrib['xyz'], sep=' ') - (0, tcp_z, 0)
        joint = spec.joint(f'jaw_{sim_side}')
        limit = slide.find('limit').attrib
        joint.range = [float(limit['lower']), float(limit['upper'])]
        joint.ref = 0
        joint.axis = flange_to_tcp @ np.fromstring(slide.find('axis').attrib['xyz'], sep=' ')
        actuator = spec.actuator(f'jaw_{sim_side}_motor')
        actuator.ctrlrange = joint.range
        effort = float(limit['effort'])
        actuator.forcerange = (-effort, effort)
        inertial(body, finger)
        pad = spec.geom(f'pad_{sim_side}')
        for geom in list(body.geoms):
            if geom.name != pad.name:
                spec.delete(geom)
        collision = finger.find('collision')
        pad.pos = flange_to_tcp @ np.fromstring(collision.find('origin').attrib['xyz'], sep=' ')
        dims = np.fromstring(collision.find('geometry/box').attrib['size'], sep=' ')
        pad.size = np.abs(flange_to_tcp @ dims) / 2


def resize_fruit(spec, names, diameter_mm):
    if diameter_mm not in (50, 58, 62, 66):
        raise ValueError('Fruit diameter must be 50, 58, 62 or 66 mm')
    for name in names:
        fruit = spec.geom(f'{name}_contact')
        scale = diameter_mm / 2000 / max(fruit.size)
        fruit.size *= scale
        fruit.pos *= scale
        fruit.mass *= scale**3
        suffix = name.rsplit('_', 1)[1]
        for mesh_name in (name, f'Calyx_{suffix}'):
            mesh = spec.mesh(mesh_name)
            if mesh is not None:
                mesh.scale *= scale


def gripper_targets(action):
    """Map the eighth action coordinate onto the two EG2 prismatic joints."""
    opening = float((np.clip(action, -1, 1) + 1) * 0.02)
    return opening, opening


def add_cameras(spec, *, wrist_eye=(0, -0.06, 0.046), wrist_aim=(0, 0.10, 0),
                environment_eye=(0.02, -0.89, 0.75), environment_aim=(0.0, -0.07, 0.70),
                environment_fovy=49.0):
    def camera(body, name, eye, target, fovy):
        forward = np.asarray(target) - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, (0, 0, 1))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        body.add_camera(name=name, pos=eye, xyaxes=(*right, *up), fovy=fovy)

    # Pilot mounting poses and intrinsics, pending calibration at the required resolutions.
    camera(spec.worldbody, 'environment_rgbd', environment_eye, environment_aim, environment_fovy)
    camera(spec.body('omnipicker_proxy'), 'wrist_rgb', wrist_eye, wrist_aim, 42.5)
