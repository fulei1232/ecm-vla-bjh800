import json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent;p=json.loads((out/'protocol.json').read_text());source=Path(p['source']);parent=source.parent
old=parent/'harvestmem_v3_N10_fullstop_20261117';recovery=parent/'harvestmem_v3_N10_recovery_20261118';edge=parent/'harvestmem_v3_N10_L2_edge_train_20261118'
def read(path):return json.loads(path.read_text())
cache={}
def cached(path):
    if path not in cache:cache[path]=read(path)
    return cache[path]
rest=np.array(p['rest']);records=read(source/'samples/audit.json')['records'];states=[]
for i,x in enumerate(records):
    if x['k']!=10:continue
    event=x['event'];offset=x['offset'];kind=x.get('source','original_expert')
    assert event!=1239
    if kind.startswith(('edge_','current_')):
        root=source if kind.startswith('current_') else edge
        meta=read(root/'teachers'/Path(x['teacher_file']).with_suffix('.json'));j=x['teacher_offset']
        state=meta['start'] if j==0 else meta['trajectory'][j-1]
    elif kind=='actual_deviation':
        pair=next(c['pair'] for c in cached(recovery/'protocol.json')['cases'] if c['event']==event and c['seed']==x['rollout_seed'])
        trace=old/'evals/full_coverage_1600_train_gate/cases'/f'pair_{pair:03d}_k10/steps.jsonl'
        state=json.loads(trace.read_text().splitlines()[offset-1])
    else:
        meta=cached(old/'teachers'/f'event_{event:04d}.json');state=meta['steps'][offset-1]['feedback'] if offset else meta['anchor']
    states.append(dict(index=i,record=x,error=(np.array(state['q'][:7])-rest).tolist(),velocity=state['qvel'][:7],hold=state['finish_streak']))
arms={}
for arm in ('control','rebalanced'):
    train=read(source/'results'/f'{arm}_400_training.json');fit=read(source/'results'/f'{arm}_400_teacher_fit.json')['rows'];exposures=train['exposures']
    rows=[dict(**s,exposures=exposures[s['index']]) for s in states];used=[s for s in rows if s['exposures']]
    assert sum(s['exposures'] for s in rows)==3200
    summary=[]
    for kind in sorted(set(s['record'].get('source','original_expert') for s in rows)):
        group=[s for s in used if s['record'].get('source','original_expert')==kind]
        if not group:continue
        e=np.array([s['error'] for s in group]);summary.append(dict(source=kind,windows=len(group),exposures=sum(s['exposures'] for s in group),min_error=e.min(0).tolist(),max_error=e.max(0).tolist()))
    e=np.array([s['error'] for s in used]);nearest={}
    for c in p['cases']:
        start=read(out/c['id']/'capture.json')['fork']['facts'];err=np.array(start['q'][:7])-rest
        d=np.max(abs(e-err),axis=1);order=np.argsort(d)[:3]
        nearest[c['id']]=[dict(index=used[j]['index'],record=used[j]['record'],distance_max_abs_rad=float(d[j]),error=used[j]['error']) for j in order]
    arms[arm]=dict(rows=rows,summary=summary,min_error=e.min(0).tolist(),max_error=e.max(0).tolist(),
        j4_near_edge_exposures=sum(s['exposures'] for s in used if s['error'][3]>=.04),j4_outside_exposures=sum(s['exposures'] for s in used if s['error'][3]>.05),
        j4_j6_combined_exposures=sum(s['exposures'] for s in used if s['error'][3]>=.04 and s['error'][5]<=-.03),nearest=nearest)
report=dict(arms=arms,description='Descriptive seven-joint query-state coverage, not full visual/history input similarity. No held-out state entered training.')
(out/'coverage.json').write_text(json.dumps(report,indent=2))
for arm,d in arms.items():print(arm,'maxJ4',d['max_error'][3],'minJ6',d['min_error'][5],'J4near',d['j4_near_edge_exposures'],'combined',d['j4_j6_combined_exposures'])
