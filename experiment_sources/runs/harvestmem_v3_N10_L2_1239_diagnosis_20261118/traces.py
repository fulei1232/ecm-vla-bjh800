import json
from pathlib import Path
out=Path(__file__).resolve().parent;p=json.loads((out/'protocol.json').read_text());source=Path(p['source']);rest=p['rest']
result={}
for arm in ('control','rebalanced'):
    root=source/'evals'/f'{arm}_400_holdout_gate';summary=json.loads((root/'summary.json').read_text())
    for pair in summary['pairs']:
        c=pair['k10']
        if c['event_id']!=1239:continue
        rows=[json.loads(l) for l in (root/'cases'/f"pair_{pair['pair_id']:03d}_k10/steps.jsonl").read_text().splitlines()]
        prev=c['anchor']['finish_streak'];steps=[];breaks=[]
        for i,x in enumerate(rows):
            err=[v-ref for v,ref in zip(x['q'][:7],rest)];cmd=[v-ref for v,ref in zip(x['command'][:7],rest)]
            badq=[j+1 for j,e in enumerate(err) if abs(e)>.05];badv=[j+1 for j,v in enumerate(x['qvel'][:7]) if abs(v)>.05]
            d=dict(t=i+1,error=err,target_error=cmd,velocity=x['qvel'][:7],hold=x['finish_streak'],badq=badq,badv=badv,guard=x['guard'],first_window=i<16)
            steps.append(d)
            if prev>0 and x['finish_streak']==0:breaks.append(dict(**d,previous_hold=prev))
            prev=x['finish_streak']
        result[f"{arm}_{c['noise_seed']}"]=dict(steps=steps,breaks=breaks,first_signal=c['first_signal'],max_hold=max(s['hold'] for s in steps),
            first_J4_out=next((s['t'] for s in steps if 4 in s['badq']),None),first_J6_out=next((s['t'] for s in steps if 6 in s['badq']),None),
            first_hold=next((s['t'] for s in steps if s['hold']>0),None),end=c['end'],
            first_guard_clip=next((s['t'] for s in steps if s['guard'].get('guard_clipped')),None),guard_clipped_steps=sum(bool(s['guard'].get('guard_clipped')) for s in steps),guard_projected_steps=sum(bool(s['guard'].get('guard_projection')) for s in steps))
(out/'traces.json').write_text(json.dumps(result,indent=2))
for name,d in result.items():
    print(name,{k:v for k,v in d.items() if k not in ('steps','breaks')})
    for x in d['steps'][8:20]:print(x['t'],'hold',x['hold'],'badq',x['badq'],'badv',x['badv'],'J4',round(x['error'][3],7),'target',round(x['target_error'][3],7),'v1',round(x['velocity'][0],7))
