"""Audit existing demonstrations before learning; never use trace labels as model inputs."""
import json,hashlib,pickle
from pathlib import Path
import numpy as np
import h5py
R=Path('/media/fulei/fuleivla/ecm_vla')
RUN=R/'runs/harvestmem_v3_S2_count_semantic_20261116'
SRC=R/'data/harvestmem_v3_dataset_20261110'
META=json.loads((SRC/'meta/episodes.json').read_text())
SPLITS={'train':[0,11,20,100,111,120],'validation':[214],'test':[221,232]}
TH={'joint_max_rad':.002,'gripper_max_m':.001,'pixel_mae_255':.5,'joint_increment_difference_rad':.002,'visible_slot_position_max_m':.002}
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 RUN.mkdir(exist_ok=False)
 report={'thresholds_fixed_before_audit':TH,'splits':SPLITS,'episodes':[],'errors':[],'count_definition':'sum(inside and present and not wind_detached); trace at identical timestep; no future labels'}
 for split,eps in SPLITS.items():
  for ep in eps:
   kind='train_clean' if ep<100 else 'train_dart' if ep<200 else 'dev_expert'
   candidates=[]
   for p in (R/f'results/harvestmem_v3_S1/replays/{kind}/count').glob(f'ep{ep}_attempt*'):
    result=json.loads((p/'result.json').read_text())
    if result['success'] and result['N']==2:candidates.append((p,result))
   assert len(candidates)==1,(ep,len(candidates))
   p,result=candidates[0];gt=[json.loads(x) for x in (p/'demo_gt.jsonl').read_text().splitlines()];trace={x['step']:x for x in map(json.loads,(p/'trace.jsonl').read_text().splitlines())}
   labels=[];bad=[];windframes=[]
   for t,g in enumerate(gt):
    assert g['timestep']==t
    n=sum(bool(f['in_basket'] and f['present'] and not f['wind_detached']) for f in g['fruits'])
    if n!=g['n_in_basket'] or n!=g['n_picked_so_far']:bad.append([t,'gt',n,g['n_in_basket']])
    if t in trace:
     z=trace[t];nt=sum(a and b and not c for a,b,c in zip(z['inside'],z['present'],z['wind_detached']))
     if nt!=n:bad.append([t,'trace',nt,n])
    labels.append(n)
    if t and any(f['wind_detached'] for f in g['fruits']) and labels[t]==labels[t-1]:windframes.append(t)
   h5=p/'demo.h5';q=[];grip=[];imgs=[];wr=[];actions=[]
   with h5py.File(h5) as f:
    group=f[f'episode_{ep}'];prompt=group['setup/task_goal'][()][0].decode()
    for t in range(len(gt)):
     x=group[f'timestep_{t}'];q.append(x['obs/joint_state'][()]);grip.append(x['obs/gripper_state'][()]);imgs.append(x['obs/front_rgb'][()]);wr.append(x['obs/wrist_rgb'][()]);actions.append(x['action/joint_action'][()])
   q=np.asarray(q);grip=np.asarray(grip);imgs=np.asarray(imgs);wr=np.asarray(wr);actions=np.asarray(actions,dtype=np.float32)
   t1,t2=[x['step'] for x in result['own_release_events']]
   assert labels[t1]==1 and labels[t2]==2
   def slots(t):
    return {x['slot']:x['position'] for x in trace[t]['visible']['tree']}
   v1,v2=slots(t1),slots(t2)
   errs={'joint_max_rad':float(np.max(abs(q[t1]-q[t2]))),'gripper_max_m':float(np.max(abs(grip[t1]-grip[t2]))),
    'pixel_mae_255':float(max(np.mean(abs(imgs[t1].astype(float)-imgs[t2])),np.mean(abs(wr[t1].astype(float)-wr[t2])))),
    'joint_increment_difference_rad':float(np.max(abs((q[t1]-q[t1-1])-(q[t2]-q[t2-1])))),
    'visible_slot_position_max_m':float(max([np.max(abs(np.array(v1[k])-v2[k])) for k in v1])) if set(v1)==set(v2) else 1e9}
   valid=all(errs[k]<=v for k,v in TH.items())
   # Canonicalize ONLY a verified boundary pair; labels/actions always come from its source history.
   item={'episode':ep,'split':split,'source':str(p),'layout_seed':result['r12_layout_seed'],'layout_sha':result['r12_layout_sha256'],
    'frames':len(gt),'count_histogram':np.bincount(labels,minlength=3).tolist(),'label_mismatches':bad,'wind_negative_frames':len(windframes),
    'entry_steps':(np.flatnonzero(np.diff(labels)>0)+1).astype(int).tolist(),'boundary_steps':[t1,t2],'pair_errors':errs,'pair_valid':valid,
    'prompt':prompt,'source_sha256':{fn:sha(p/fn) for fn in ['demo.h5','demo_gt.jsonl','trace.jsonl','result.json']}}
   if split=='train':
    m=META[ep];assert len(gt)==m['timesteps']
    for t in [30,t1,t2,len(gt)-1]:
     with (SRC/f'data/{m["first_sample"]+t-30}.pkl').open('rb') as f:s=pickle.load(f)
     assert np.allclose(s['state'][:7],q[t],atol=1e-6)
     assert np.array_equal(s['image'],imgs[t]);assert np.allclose(s['actions'][0],actions[t],atol=1e-6),(ep,t)
    item['first_source_sample']=m['first_sample']
   dump(RUN/f'episodes/{ep}/metadata.json',item)
   # Exact raw existing observations; derived count is stored out of band, not concatenated with state/prompt.
   np.savez_compressed(RUN/f'episodes/{ep}/raw.npz',image=imgs,wrist_image=wr,state=np.concatenate([q,grip[:,:1]],axis=-1).astype(np.float32),actions=actions,count=np.asarray(labels,dtype=np.int32))
   dump(RUN/f'episodes/{ep}/gt.json',gt)
   report['episodes'].append(item)
   if bad:report['errors'].append({'episode':ep,'mismatches':bad})
 for a,b in zip(SPLITS['train'][:3],SPLITS['train'][3:]):
  rows={x['episode']:x for x in report['episodes']};assert rows[a]['layout_sha']==rows[b]['layout_sha']
 assert len({x['layout_sha'] for x in report['episodes']})==6
 report['all_candidates_passed']=all(x['pair_valid'] for x in report['episodes'])
 report['pair_policy']='Reject candidates failing fixed thresholds; retain native action/count supervision. No threshold relaxation.'
 report['accepted_pairs_by_split']={s:[x['episode'] for x in report['episodes'] if x['split']==s and x['pair_valid']] for s in SPLITS}
 report['passed']=not report['errors'] and all(len(report['accepted_pairs_by_split'][s])>=n for s,n in [('train',3),('validation',1),('test',1)])
 dump(RUN/'label_pair_audit.json',report)
 print(json.dumps({k:v for k,v in report.items() if k!='episodes'}))
 for x in report['episodes']:print(json.dumps({k:x[k] for k in ['episode','frames','count_histogram','boundary_steps','pair_errors','pair_valid','label_mismatches']}))
 assert report['passed'],'audit failed: do not train'
if __name__=='__main__':main()
