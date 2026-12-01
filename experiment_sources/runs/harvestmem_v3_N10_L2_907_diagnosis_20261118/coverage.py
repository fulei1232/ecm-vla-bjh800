import json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent;p=json.loads((out/'protocol.json').read_text());source=Path(p['source']);parent=source.parent
old=parent/'harvestmem_v3_N10_fullstop_20261117';recovery=parent/'harvestmem_v3_N10_recovery_20261118'
def read(path):return json.loads(path.read_text())
cache={}
def cached(path):
    if path not in cache:cache[path]=read(path)
    return cache[path]
rest=np.array(p['rest']);records=read(source/'samples/audit.json')['records'];states=[]
for i,x in enumerate(records):
    if x['k']!=10:continue
    event=x['event'];offset=x['offset'];kind=x.get('source','original_expert')
    if kind.startswith('edge_'):
        meta=read(source/'teachers'/Path(x['teacher_file']).with_suffix('.json'));j=x['teacher_offset']
        state=meta['start'] if j==0 else meta['trajectory'][j-1]
    elif kind=='actual_deviation':
        pair=next(c['pair'] for c in cached(recovery/'protocol.json')['cases'] if c['event']==event and c['seed']==x['rollout_seed'])
        trace=old/'evals/full_coverage_1600_train_gate/cases'/f'pair_{pair:03d}_k10/steps.jsonl'
        state=json.loads(trace.read_text().splitlines()[offset-1])
    else:
        meta=cached(old/'teachers'/f'event_{event:04d}.json');state=meta['steps'][offset-1]['feedback'] if offset else meta['anchor']
    states.append(dict(index=i,record=x,error=(np.array(state['q'][:7])-rest).tolist(),velocity=state['qvel'][:7],hold=state['finish_streak']))
arms={}
for arm in ('control','edge'):
    train=read(source/'results'/f'{arm}_400_training.json');fit=read(source/'results'/f'{arm}_400_teacher_fit.json')['rows'];exposures=train['exposures'];rows=[]
    for s in states:rows.append(dict(**s,exposures=exposures[s['index']]))
    assert sum(s['exposures'] for s in rows)==3200
    summary=[]
    for kind in ('original_expert','actual_deviation','edge_hold','edge_gentle'):
        group=[s for s in rows if s['record']['event']==907 and s['record'].get('source','original_expert')==kind]
        fitted=[r for r in fit if r['event']==907 and r['k']==10 and r.get('source','original_expert')==kind]
        summary.append(dict(source=kind,windows=len(group),exposures=sum(s['exposures'] for s in group),fit_mae=float(np.mean([s['mean_joint_error'] for s in fitted])),
            joint_mae=np.mean([s['joint_mae'] for s in fitted],axis=0).tolist()))
    initial=[r for r in fit if r['event']==907 and r['k']==10 and r['offset']==0]
    arms[arm]=dict(rows=rows,summary907=summary,initial907=initial)
report=dict(arms=arms,description='Descriptive q/qvel coverage only. Actual model input and history remain unchanged.')
(out/'coverage.json').write_text(json.dumps(report,indent=2))
for arm,data in arms.items():
    print(arm,'summary',data['summary907'])
    print(arm,'initial',[(r['noise_seed'],r['joint_mae'],r['mean_joint_error']) for r in data['initial907']])
    print(arm,'907_covered',[(s['record'],s['exposures'],s['error'],s['hold']) for s in data['rows'] if s['record']['event']==907 and s['exposures']])
