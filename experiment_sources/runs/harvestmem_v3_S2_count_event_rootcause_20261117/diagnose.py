"""Fixed-weight CPU diagnosis. Test232/1197 are never loaded. No optimizer."""
import os,sys,json,hashlib,ast
from pathlib import Path
import numpy as np
ROOT=Path('/media/fulei/fuleivla/ecm_vla')
R=ROOT/'runs/harvestmem_v3_S2_count_event_train_20261117'
BASE=ROOT/'runs/harvestmem_v3_S2_count_isolated_20261117'
D=ROOT/'runs/harvestmem_v3_S2_count_event_rootcause_20261117'
sys.path[:0]=[str(R),str(BASE),str(ROOT)]
import torch
from event_model import EventReader,EventCounter,load_episode,predict,decode,event_targets
from settings import OLD
REST=np.array([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
torch.set_num_threads(2)

def save(name,x): (D/(name+'.json')).write_text(json.dumps(x,indent=2))
def truth_for(ep):
 p=Path(ep['metadata']['source']);return json.loads((p/'gt.json').read_text()) if ep['name'].startswith('expert_') else [json.loads(s) for s in (p/'trace.jsonl').read_text().splitlines()]
def load_model(step):
 m=EventReader().eval();m.load_state_dict(torch.load(R/f'checkpoints/step{step}.pt',map_location='cpu',weights_only=True)['model']);return m

def audit_event(ep,gt,prob,t,step):
 raw=np.load(R/'data'/ep['name']/'states.npy');a=max(0,t-12);b=min(len(raw),t+13);_,writes=decode(prob,raw)
 prev=gt[t-1]['fruits'];fruits=gt[t]['fruits'];slots=[i for i,(f,g) in enumerate(zip(prev,fruits)) if not f['in_basket'] and g['in_basket'] and g['present'] and not g['wind_detached']];assert len(slots)==1
 slot=slots[0];k=a+int(prob[a:b,1].argmax());last_close=np.flatnonzero(raw[:t+1,7]<=.03);last_close=int(last_close[-1])
 open_times=np.flatnonzero(raw[last_close:t+1,7]>=.035)+last_close;opening=int(open_times[0]) if len(open_times) else None
 c=EventCounter();trace=[]
 for i,(p,q) in enumerate(zip(prob,raw)):
  before={'armed':c.armed,'count':c.count};count,delta=c.step(p,q[7])
  if a<=i<b:trace.append({'t':i,'p_add':float(p[1]),'gripper':float(q[7]),'arm_before':before['armed'],'arm_after':c.armed,'count':count,'write':delta,'true_count':int(ep['counts'][i]),'fruit_z':gt[i]['fruits'][slot]['pos'][2],'front_pixels':gt[i]['fruits'][slot]['front_pixels'],'in_basket':gt[i]['fruits'][slot]['in_basket'],'grasped':gt[i].get('grasped')})
 high_open=[i for i in range(a,b) if prob[i].argmax()==1 and prob[i,1]>=.5 and raw[i,7]>=.035]
 return {'name':ep['name'],'split':ep['metadata']['split'],'step':step,'event':t,'slot':slot,'opening':opening,'opening_lead':t-opening if opening is not None else None,'peak_t':k,'peak_p':float(prob[k,1]),'p_at_truth':float(prob[t,1]),'max_p_post0to4':float(prob[t:min(t+5,len(raw)),1].max()),'high_open':high_open,'nearby_writes':[w for w in writes if a<=w['expanded_t']<b],'front_visible_at_event':gt[t]['fruits'][slot]['front_pixels'],'last_front_visible_before_event':next((i for i in range(t,-1,-1) if gt[i]['fruits'][slot]['front_pixels']>0),None),'trace':trace}

def main():
 D.mkdir(exist_ok=True);(D/'predictions').mkdir(exist_ok=True)
 pre=json.loads((R/'preflight.json').read_text());names=pre['splits']['train']+pre['splits']['validation']+['test_reference87']
 assert not any('232' in n or '1197' in n for n in names)
 save('protocol',{'allowed_episodes':names,'test232_and1197_opened':False,'optimizer_updates':0,'actor_loaded':False,'device':'cpu','model_steps':[200,800],'reference87':'diagnosis only; not used to select thresholds or checkpoints','purpose':'separate physical labels, recognition, and write eligibility; no candidate repair is deployed or tuned'})
 models={k:load_model(k) for k in [200,800]};events=[];labels=[];weights=[]
 for name in names:
  ep=load_episode(name);gt=truth_for(ep);q=np.load(R/'data'/name/'states.npy');y=ep['counts'];entry=np.flatnonzero(np.diff(y)>0)+1
  assert len(gt)==len(y) and all(g['timestep']==i for i,g in enumerate(gt))
  physical=np.array([sum(f['in_basket'] and f['present'] and not f['wind_detached'] for f in g['fruits']) for g in gt]);assert np.array_equal(y,physical)
  gripper=np.array([g['gripper_qpos'][0] for g in gt]);griperror=float(abs(q[:,7]-gripper).max());assert griperror<1e-7
  qerr=max(float(abs(q[i,:7]-np.asarray(g['joint_qpos'])).max()) for i,g in enumerate(gt)) if 'joint_qpos' in gt[0] else None
  labels.append({'name':name,'frames':len(y),'entry_steps':entry.tolist(),'label_mismatches':int(np.sum(y!=physical)),'gripper_same_t_max_error':griperror,'joint_same_t_max_error':qerr,'original_replay_metadata':ep['metadata']})
  near=np.zeros(len(y),bool)
  for t in entry:near[max(0,t-8):min(len(y),t+9)]=True
  hard=near|((y==2)&(np.max(abs(q[:,:7]-REST),axis=1)>.2));target=event_targets(y);masks=[target>0,(target==0)&hard,(target==0)&~hard];sizes=[int(x.sum()) for x in masks]
  if ep['metadata']['split']=='train':weights.append({'name':name,'frames_in_event_hard_other':sizes,'per_frame_weights':[w/n if n else None for w,n in zip([.4,.3,.3],sizes)],'positive_to_one_hard_negative_weight':(.4/sizes[0])/(.3/sizes[1]) if sizes[0] and sizes[1] else None,'hard_holds_near_events':int(np.sum((target==0)&near)),'hard_holds_other':int(np.sum((target==0)&hard&~near))})
  for step,m in models.items():
   # Step800 is training/validation diagnosis only; do not revisit any held-out model selection.
   if name=='test_reference87' and step!=200:continue
   prob=predict(m,ep['features'],ep['states'],'cpu');counts,writes=decode(prob,q)
   save('predictions/'+name+f'_step{step}',{'probabilities':prob.tolist(),'counts':counts.tolist(),'writes':writes})
   for t in entry:events.append(audit_event(ep,gt,prob,int(t),step))
  print('done',name,flush=True)
 save('label_alignment',labels);save('event_timing',events);save('loss_weight_audit',weights)
 # The writer must accept correct physical pulses; without the open gate, assess the existing signals only.
 ep=load_episode('test_reference87');q=np.load(R/'data/test_reference87/states.npy');p=np.asarray(json.loads((D/'predictions/test_reference87_step200.json').read_text())['probabilities']);oracle=np.eye(3)[event_targets(ep['counts'])];oc,ow=decode(oracle,q);assert np.array_equal(oc,ep['counts'])
 armed=False;closed_before=False;writes=[]
 for t,(p_t,q_t) in enumerate(zip(p,q)):
  closed=q_t[7]<=.03
  if closed and not closed_before:armed=True
  closed_before=closed
  if armed and p_t.argmax()==1 and p_t[1]>=.5:
   writes.append(t);armed=False
 save('writer_isolation',{'reference87_oracle_pulses_exact':True,'oracle_writes':ow,'fixed_predictions_without_open_gate_write_times':writes,'interpretation':'Ablation for attribution only, not a proposed deployment or threshold tuning.'})
 # Fixed-weight local perturbations assess signal sensitivity, not valid substitute trajectories.
 probes=[]
 for name in ['expert_0','expert_214','val_hold207','test_reference87']:
  ep=load_episode(name);features=ep['features'];states=ep['states'];gt=truth_for(ep);orig=np.asarray(json.loads((D/f'predictions/{name}_step200.json').read_text())['probabilities'])
  for t_ in np.flatnonzero(np.diff(ep['counts'])>0)+1:
   t=int(t_);a=max(1,t-12);b=min(len(states),t+5)
   for intervention in ['hold_visual','hold_gripper','hold_arm_joints']:
    f=np.array(features[:b]);q=states[:b].copy()
    if intervention=='hold_visual':f[a:b]=f[a-1]
    elif intervention=='hold_gripper':q[a:b,7]=q[a-1,7]
    else:q[a:b,:7]=q[a-1,:7]
    pp=predict(models[200],f,q,'cpu')[:,1]
    probes.append({'name':name,'event':t,'intervention':intervention,'start':a,'end_exclusive':b,'native_p':orig[a:b,1].tolist(),'intervention_p':pp[a:b].tolist(),'native_peak_t':int(a+orig[a:b,1].argmax()),'intervention_peak_t':int(a+pp[a:b].argmax()),'native_max_post0to4':float(orig[t:b,1].max()),'intervention_max_post0to4':float(pp[t:b].max())})
 save('causal_sensitivity_probes',{'rows':probes,'limitation':'Input freezes may be out of distribution; sensitivity does not prove exclusive causal reliance or a successful repair.'})
 save('complete',{'completed':True,'no_training':True,'no_gpu_use':True,'heldout232_1197_not_read':True})
 print('diagnosis_completed',flush=True)
if __name__=='__main__':main()
