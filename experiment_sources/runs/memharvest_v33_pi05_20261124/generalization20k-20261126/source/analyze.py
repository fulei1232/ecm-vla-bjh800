"""Final aggregate and offline trajectory diagnosis, with completeness assertions."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

out=Path(sys.argv[1])
coll=Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_collection_v2_20261124')
plans=json.loads((out/'plan.json').read_text())
fixed=json.loads((coll/'fixed-trajectories.json').read_text())['item_paths']
scenes={s['id']:s for s in json.loads((coll/'scenes.json').read_text())['scenes']}
poses={k:np.array(p['position_m'])-.105*np.array(p['forward']) for k,p in fixed.items()}
rows=[json.loads((out/c['id']/'result.json').read_text()) for c in plans]
assert len(rows)==len({r['id'] for r in rows})==27
assert all(r['policy']['checkpoint'].endswith('/checkpoints/20000') for r in rows)
assert all(r['perception_mode']=='dynamic' for r in rows)
groups={}
for r in rows:
    r['grasp_and_detach']=r['target_detached'] and any(e['type']=='HOLD_CONFIRMED' for e in r['events'])
    r['undetected_non_targets']=[s['id'] for s in scenes[r['scene']]['slots']
        if s['present'] and s['id']!=r['target'] and min(
            (np.linalg.norm(np.array(s['center_m'])-a[0]) for a in r['detected_anchors'].values()),default=9)>.045]
    frames=json.loads((out/r['id']/'trace.json').read_text())
    sframes=[f for f in frames if f['skill']=='S']
    if r['shift_mm'] and sframes:
        last=sframes[-1]['t']
        points=np.array([f['tcp'] for f in sframes if f['t']>=last-5])
        distances={k:float(np.median(np.linalg.norm(points-p,axis=1))*1000) for k,p in poses.items()}
        nearest=min(distances,key=distances.get)
        r['nearest_training_pregrasp']=nearest
        r['last_5s_median_distance_to_training_pregrasp_mm']=distances[nearest]
        r['minimum_S_jaw_command_m']=min(f['jaw_cmd'] for f in sframes)
for shift in (0,50,100):
    g=[r for r in rows if r['shift_mm']==shift]
    assert len(g)==9
    counts={key:sum(bool(r[key]) for r in g) for key in
            ('target_detected','target_detached','grasp_and_detach','target_in_basket','strict_success',
             'released_in_basket','returned_open','timed_out','still_held','hold_lost','wrong_pick',
             'collateral_detachment')}
    detected=[r for r in g if r['target_detected']]
    groups[str(shift)]=dict(n=9,**counts, detected_subset_n=len(detected),
        detected_subset_strict_success=sum(r['strict_success'] for r in detected),
        max_erased_target_fraction=max((r['target_erased_fraction'] or 0) for r in g),
        max_anchor_error_mm=max((r['anchor_error_mm'] or 0) for r in g),
        grasp_not_initiated=sum(not any(e['type']=='GRASP_CLOSE' for e in r['events']) for r in g))
novel=[r for r in rows if r['shift_mm']]
diagnosis=dict(novel_n=len(novel),
    stalled_within_15mm_of_training_pregrasp=sum(r.get('last_5s_median_distance_to_training_pregrasp_mm',1e9)<15 for r in novel),
    stayed_open_above_39mm=sum(r.get('minimum_S_jaw_command_m',0)>.039 for r in novel))
clean_targets=[t for t in fixed if all(r['target_detected'] and not r['undetected_non_targets']
              and r['target_erased_fraction']==0 for r in rows if r['target']==t)]
clean_pair={}
for shift in (0,50,100):
    g=[r for r in rows if r['target'] in clean_targets and r['shift_mm']==shift]
    clean_pair[str(shift)]=dict(n=len(g),target_detached=sum(r['target_detached'] for r in g),
                              strict_success=sum(r['strict_success'] for r in g))
provenance=json.loads((out/'provenance.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in provenance['file_sha256'].items())
provenance['final_test_script_sha256']=hashlib.sha256((out.parent/'source/generalize.py').read_bytes()).hexdigest()
provenance['server_equivalence']=json.loads((out/'server-equivalence.json').read_text())
result=dict(total=27,completed=27,conditions=groups,diagnosis=diagnosis,
            clean_paired_targets=clean_targets,clean_paired_conditions=clean_pair,
            limitations=['Known-target control test; no Chinese/VLM selection or full harness close_guard.',
                         'One seed and one displaced direction per target and magnitude; not a population success-rate estimate.',
                         'Six missing-target cases were blocked before policy execution; 21 cases actually executed.',
                         'Baseline Apple_007 has gripper/branch contact at the offline nominal grasp waypoint.',
                         'Cradle gripper differs from training hardware, but is fixed across all paired conditions.'],
            provenance=provenance,cases=rows)
(out/'final-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(conditions=groups,diagnosis=diagnosis),ensure_ascii=False,indent=2))
