"""Referee checks initial masks; never supplies missing anchors to the learner."""
import json
import sys
from collect_dagger import *

root=REPO/'runs/memharvest_v33_dagger_r1_20261126'
for marker in sorted(root.glob('episodes/*/accepted.json')):
    if (marker.parent/'isolation-audit.json').exists():
        continue
    case=json.loads((marker.parent/'case.json').read_text())
    meta=json.loads(marker.read_text())
    with VlaOrchardExecutor(REPO,COLL,case['setting'],None,gripper_design='cradle') as ex:
        rgb,depth,_,cam=ex.render_sensors()
        non_targets=build_non_target_slots(meta['intervention']['target_dynamic_id'],ex.setting['slots'],
                                          meta['intervention']['anchors'],radius_padding_m=ex.radius_padding_m,
                                          stem_extension_m=ex.stem_extension_m)
        _,opacity=isolate(rgb,depth,cam,non_targets,depth_kind='z')
        ex.env_renderer.enable_segmentation_rendering()
        seg=ex.env_renderer.render()
        ex.env_renderer.disable_segmentation_rendering()
        rows=[]
        for slot in case['setting']['slots']:
            if not slot['present']:
                continue
            gids=np.where(ex.model.geom_bodyid==ex.model.body(slot['id']).id)[0]
            mask=np.isin(seg[...,0],gids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))
            rows.append(dict(target=slot['id'],visible=int(mask.sum()),unmasked=int((opacity[mask]<.5).sum())))
        ambiguous=[r for r in rows if r['target']!=case['target'] and r['unmasked']>=40
                   and r['unmasked']>.1*r['visible']]
        report=dict(episode=case['id'],passed=not ambiguous,fruits=rows,ambiguous=ambiguous)
        dump(marker.parent/'isolation-audit.json',report)
        print(json.dumps(report),flush=True)
