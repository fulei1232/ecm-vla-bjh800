from common import *
from receipt_memory import ReceiptMemory,self_check
from fruit_picking.task_v2_spec import TaskV2Spec,task_layout
import numpy as np

spec=json.loads((RUN/'protocol.json').read_text());eps=json.loads((DATA/'meta/episodes.json').read_text())
native=dataclasses.replace(TaskV2Spec(version='v2'),budget=2800,count_n_max=10,start_delay_max=0,early_start_failure=False)
rows=[]
def truth_count(observation):
    return sum(bool(f['in_basket']) and not bool(f['wind_detached']) for f in observation['fruits'])
for ep in sorted({r['episode'] for r in spec['train']}):
    row=next(r for r in spec['train'] if r['episode']==ep);meta=eps[ep];base=Path(meta['h5']).parent.parent
    manifest=json.loads((base/f"ep{meta['train_episode']}_manifest.json").read_text());gt=[json.loads(s) for s in (base/manifest['gt']).read_text().splitlines()]
    basket=task_layout('count',row['seed'],'v2',native).basket;m=ReceiptMemory(basket,0.)
    first=gt[0];m.observe(0,None,first['gripper_qpos'],first['tcp_pos']);previous_count=truth_count(first)
    for t in range(1,len(gt)):
        command=gt[t-1]['executed_action']
        if command is None:break
        x=gt[t];event=m.observe(t,float(command[7]),x['gripper_qpos'],x['tcp_pos'])
        if event:
            current=truth_count(x);label=int(current>previous_count);previous_count=current
            rows.append(dict(episode=ep,N=row['N'],layout=row['layout_sha256'],source='expert_prefix',label=label,**event))
for path in sorted((RUN/'memory').glob('empty_*.json')):
    meta=json.loads(path.read_text());row=meta['row'];basket=task_layout('count',row['seed'],'v2',native).basket;m=ReceiptMemory(basket,0.)
    trace=meta['trace'];m.observe(0,None,trace[0]['fingers'],trace[0]['tcp'])
    for t,x in enumerate(trace,1):
        event=m.observe(t,x['gripper'],x['fingers'],x['tcp'])
        if event:rows.append(dict(episode=row['episode'],N=row['N'],layout=row['layout_sha256'],source='empty_release',label=0,**event))
usable=[r for r in rows if r['closed_gap_score'] is not None]
x=np.asarray([r['closed_gap_score'] for r in usable]);y=np.asarray([r['label'] for r in usable],bool)
assert y.any() and (~y).any() and all(r['episode'] in {q['episode'] for q in spec['train']} for r in rows)
values=np.unique(x);thresholds=(values[:-1]+values[1:])/2
scores=np.asarray([.5*((x[y]>=t).mean()+(x[~y]<t).mean()) for t in thresholds]);best=np.flatnonzero(scores==scores.max());chosen=int(best[len(best)//2]);threshold=float(thresholds[chosen])
result=dict(threshold=threshold,feature='median excess finger gap above commanded empty gap over last5consecutive closed-command observations before opening',
    train_only=True,positives=int(y.sum()),negatives=int((~y).sum()),insufficient_closure=sum(r['closed_gap_score'] is None for r in rows),
    train_true_positive_rate=float((x[y]>=threshold).mean()),train_false_positive_rate=float((x[~y]>=threshold).mean()),train_balanced_accuracy=float(scores[chosen]),
    positive_range=[float(x[y].min()),float(x[y].max())],negative_range=[float(x[~y].min()),float(x[~y].max())],self_checks=self_check(),rows=rows,
    interpretation='Proprioceptive carrying evidence + causal release in calibrated basket region. Does not directly observe basket receipt. Full autonomous rollouts measure any resulting count errors; no GT correction.')
write_json(RUN/'memory/calibration.json',result);print('MEMORY_CALIBRATION',{k:v for k,v in result.items() if k!='rows'},flush=True)
