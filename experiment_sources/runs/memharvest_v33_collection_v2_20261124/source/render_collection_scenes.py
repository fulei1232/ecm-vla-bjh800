"""Render the 15 frozen MemHarvest scene definitions with preview maturity materials."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from orchard import add_cameras, install_eg2, resize_fruit
from scan import REST, add_basket


def add_preview_materials(spec, textures_dir):
    original = spec.material('fruit_studio')
    texture_format = spec.texture('fruit_studio').colorspace
    for ripeness in range(3):
        name = f'maturity_preview_{ripeness}'
        spec.add_texture(name=name, type=mj.mjtTexture.mjTEXTURE_2D, colorspace=texture_format,
                         file=str((textures_dir / f'fruit-{ripeness}.png').resolve()))
        textures = [''] * int(mj.mjtTextureRole.mjNTEXROLE)
        textures[int(mj.mjtTextureRole.mjTEXROLE_RGB)] = name
        spec.add_material(name=name, textures=textures, emission=original.emission,
                          roughness=original.roughness, shininess=original.shininess,
                          specular=original.specular, reflectance=original.reflectance)


def render(args):
    cfg = json.loads(args.config.read_text())
    scene_file = args.orchard / 'scene.xml'
    original_fruit = [fruit['id'] for fruit in
                      json.loads((args.orchard / 'tree_manifest.json').read_text())['apples']]
    frames = []
    labels = []
    width, height = 1280, 960
    scenes = cfg['scenes'] if args.scene is None else [s for s in cfg['scenes'] if s['id'] == args.scene]
    if not scenes:
        raise ValueError(f'Unknown scene {args.scene}')
    for setting in scenes:
        active = {fruit['id']: fruit for fruit in setting['slots'] if fruit['present']}
        spec = mj.MjSpec.from_file(str(scene_file))
        add_preview_materials(spec, args.textures)
        for base_fruit in original_fruit:
            if base_fruit not in active:
                spec.delete(spec.equality(f'stem_{base_fruit}'))
                spec.delete(spec.body(base_fruit))
        for name, fruit in active.items():
            resize_fruit(spec, [name], fruit['diameter_mm'])
            spec.geom(f'visual_{name}').material = f"maturity_preview_{fruit['ripeness_score']}"
            spec.body(name).pos = fruit['center_m']
        install_eg2(spec, args.eg2)
        add_basket(spec)
        add_cameras(spec)
        model = spec.compile()
        model.vis.quality.offsamples = 0
        data = mj.MjData(model)
        arm = [model.joint(f'joint_{i}').qposadr.item() for i in range(1, 8)]
        jaws = [model.joint(f'jaw_{side}').qposadr.item() for side in ('left', 'right')]
        data.qpos[arm] = REST
        data.qpos[jaws] = 0.04
        mj.mj_forward(model, data)
        with mj.Renderer(model, height=height, width=width) as renderer:
            renderer.update_scene(data, camera='environment_rgbd')
            rgb = renderer.render()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render()
        frame_label = np.zeros(rgb.shape[:2], dtype=np.uint8)
        color_summary = {}
        for marker, (name, fruit) in enumerate(active.items(), start=1):
            visible = ((segmentation[..., 0] == model.geom(f'visual_{name}').id)
                       & (segmentation[..., 1] == mj.mjtObj.mjOBJ_GEOM))
            frame_label[visible] = marker
            if visible.any():
                color_summary[name] = [fruit['ripeness_score'], np.median(rgb[visible], axis=0).round().astype(int).tolist()]
        frames.append(rgb)
        labels.append(frame_label)
        print(setting['id'], len(active), len(color_summary), color_summary, flush=True)
    with args.out.open('xb') as handle:
        np.savez_compressed(handle, rgb=frames, labels=labels,
                            scene_ids=np.array([s['id'] for s in scenes]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('orchard', 'eg2', 'config', 'textures', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--scene')
    render(parser.parse_args())
