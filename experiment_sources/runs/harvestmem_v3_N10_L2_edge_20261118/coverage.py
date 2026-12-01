from pathlib import Path
import json,hashlib
out=Path(__file__).resolve().parent
p=json.loads((out/'protocol.json').read_text());parent=Path(p['l2']).parent
old=parent/'harvestmem_v3_N10_fullstop_20261117';recovery=parent/'harvestmem_v3_N10_recovery_20261118'
records=json.loads((Path(p['l2'])/'results/l2_400_training.json').read_text())
cache={};rows=[]
def read(path):return json.loads(path.read_text())
def cached(path):
    if path not in cache:cache[path]=read(path)
    return cache[path]
for i,(x,n) in enumerate(zip(records['records'],records['exposures'])):
    if x['k']!=10:continue
    event=x['event'];offset=x['offset'];kind=x.get('source','original_expert')
    if kind=='actual_deviation':
        pair=next(c['pair'] for c in cached(recovery/'protocol.json')['cases'] if c['event']==event and c['seed']==x['rollout_seed'])
        receipt=read(recovery/'teachers'/f'case_{pair:02d}_{offset:02d}.json')
        f=old/'evals/full_coverage_1600_train_gate/cases'/f'pair_{pair:03d}_k10'/'steps.jsonl'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt['source_sha']
        state=json.loads(f.read_text().splitlines()[offset-1])
    else:
        teacher=cached(old/'teachers'/f'event_{event:04d}.json')
        state=teacher['steps'][offset-1]['feedback'] if offset else teacher['anchor']
    errors=[q-r for q,r in zip(state['q'][:7],p['rest'])];v=state['qvel'][:7];h=state['finish_streak']
    ep=max(map(abs,errors));speed=max(map(abs,v));stable=ep<=.05 and speed<=.05 and h>0
    rows.append(dict(index=i,event=event,kind=kind,offset=offset,exposures=n,error=errors,velocity=v,hold=h,
        eligible=stable,edge_pos=stable and ep>=.04,edge_speed=stable and speed>=.04))
assert sum(r['exposures'] for r in rows)==3200
(out/'coverage.json').write_text(json.dumps(rows,indent=2))
for label,pred in [('all',lambda x:True),('eligible',lambda x:x['eligible']),('pose_edge',lambda x:x['edge_pos']),('vel_edge',lambda x:x['edge_speed']),('hold>=18',lambda x:x['hold']>=18),('edge_and_hold>=18',lambda x:(x['edge_pos'] or x['edge_speed']) and x['hold']>=18),('J3_low',lambda x:x['eligible'] and x['error'][2]<=-.04),('J6_low',lambda x:x['eligible'] and x['error'][5]<=-.04)]:
    sel=[x for x in rows if pred(x)];print(label,len(sel),sum(x['exposures'] for x in sel),[(x['event'],x['offset'],x['hold']) for x in sel] if 0<len(sel)<8 else '')
