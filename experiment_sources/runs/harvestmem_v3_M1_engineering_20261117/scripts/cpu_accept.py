import sys,json,csv,hashlib,inspect,ast
from pathlib import Path
from collections import Counter
import numpy as np,h5py
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/harvestmem_v3')]
from memory_management.count_decision import ReleaseTrigger,DecisionController,DecisionSpec,validate_count_inputs,next_target

def save(n,d): (OUT/n).write_text(json.dumps(d,indent=2,ensure_ascii=False))
def unit_checks():
 b={'center':[0,0,0],'height':.1,'inner_half':.1};tr=ReleaseTrigger(b);above=[0,0,.5]
 assert not tr.observe(0,None,[.04,.04],above)
 assert not tr.observe(1,-1,[.0306,.034],above)
 assert not tr.observe(2,1,[.04,.04],above)
 assert not tr.observe(2,1,[.04,.04],above)
 assert not tr.observe(3,1,[.04,.04],above)
 assert tr.observe(4,1,[.04,.04],above)
 assert not tr.observe(4,1,[.04,.04],above)
 assert not tr.observe(5,1,[.04,.04],above)
 # Closed command arms even when fingers never drop below .03; outside opening cancels.
 tr.reset();tr.observe(0,None,[.04,.04],above);tr.observe(1,-1,[.04,.04],above)
 for t in [2,3,4]:assert not tr.observe(t,1,[.04,.04],[.2,0,.5])
 assert not tr.observe(5,1,[.04,.04],above)
 tr.reset();assert not tr.armed
 for k,a in [(1.5,True),(-1,True),(11,True),(True,True),(1,1),(None,True)]:
  try:validate_count_inputs(k,a)
  except ValueError:pass
  else:raise AssertionError((k,a))
 assert int(validate_count_inputs(10,True)[0])==10
 # No truth/count arguments. The same motion schedules a target even if an audit copy says done.
 logs=[]
 for audit in [dict(k=0,N=2,phase='pick',basket_confirmed=False),dict(k=10,N=2,phase='return',basket_confirmed=True)]:
  c=DecisionController(b,[0,0,.5],np.zeros(7));out=[]
  for t in range(31):out.append(c.observe(t,None if t==0 else 1,[.04,.04],above,np.zeros(7),[(3,[.5,.4,.5])]))
  assert c.pending_target==3;c.planner_handoff()
  c.observe(31,-1,[.035,.04],above,np.zeros(7),[(3,[.5,.4,.5])])
  for t in range(32,35):event=c.observe(t,1,[.04,.04],above,np.zeros(7),[(3,[.5,.4,.5])])
  assert event['release_complete'] and event['interrupt_chunk'] and c.decision_active
  for t in range(35,51):event=c.observe(t,1,[.04,.04],[.1,.1,.5],np.ones(7),[(3,[.5,.4,.5])])
  assert event['signal']=='continue' and c.pending_target==3;out.append(event);logs.append(out)
 assert logs[0]==logs[1]
 c=DecisionController(b,[0,0,.5],np.zeros(7));c.phase='local'
 c.observe(0,None,[.04,.04],above,np.zeros(7),[]);c.observe(1,-1,[.035,.04],above,np.zeros(7),[])
 for t in range(2,5):c.observe(t,1,[.04,.04],above,np.zeros(7),[])
 for t in range(5,21):event=c.observe(t,1,[.04,.04],above,np.zeros(7),[])
 assert c.decision_active and c.pending_target is None
 # no candidate is independent of completion (currently at rest: signal stop describes actual motion).
 assert not hasattr(c,'count')
 return {'causal_previous_command':True,'close_above_003':True,'duplicates_idempotent':True,'outside_open_clears':True,'reset':True,'invalid_count_rejected':True,'count_blind_control':True,'no_count_write':True,'stop_gate_stays_on':True}

save('cpu_unit.json',unit_checks())
M0=ROOT/'runs/harvestmem_v3_M0_readonly_20261117'
split={x['global_episode']:x['split'] for x in json.loads((M0/'layout_split.json').read_text())['rows']}
eps=[x for x in json.loads((ROOT/'data/harvestmem_v3_dataset_20261110/meta/episodes.json').read_text()) if x['task']=='FruitCount']
assert len(eps)==200 and max(e['global_episode'] for e in eps)==199
# Spec frozen before replay. Train and holdout reported separately, no threshold adjustment.
spec={'release_threshold':.0392,'open_frames':3,'decision_spec':DecisionSpec().__dict__,
 'source':'existing proposal; decision separation chosen from M0 train-only measurements',
 'holdout_used_for_tuning':False,'reserved_read':False,'units':unit_checks()}
train_csv=[x for x in csv.DictReader((M0/'decision_points.csv').open()) if x['split']=='train']
by_n=Counter(int(x['N']) for x in train_csv);spec['single_N']=max(sorted(by_n),key=by_n.get);spec['train_events_by_N']=dict(by_n)
spec['class_counts']=dict(Counter(x['expert_decision'] for x in train_csv))
spec['proposed_future_sampling']={'decision_continue':.5,'decision_stop':.5,'status':'pre-registered candidate, no training authorized'}
spec['proposed_future_thresholds']={'stop_recall_min':.9,'continue_recall_min':.9,'uncertain_rate_max':.1,'boundary_flip_min':.8,'same_side_stability_min':.9,'per_N_k':'report all strata and counts; no aggregation to hide failure','status':'train-only preregistration for later budget discussion'}
save('frozen_engineering_spec.json',spec)
results=[];inputs=[]
for ep in sorted(eps,key=lambda e:(split[e['global_episode']]!='train',e['global_episode'])):
 base=Path(ep['h5']).parent.parent;m=json.loads((base/f"ep{ep['train_episode']}_manifest.json").read_text());p=base/m['gt'];raw=p.read_bytes();rows=[json.loads(s) for s in raw.splitlines()]
 with h5py.File(ep['h5'],'r') as h:
  group=h[f"episode_{ep['h5_episode']}"];layout=json.loads(group['setup/layout_json'][()]);basket=layout['basket']
 inputs.append({'path':str(p),'sha256':hashlib.sha256(raw).hexdigest()})
 tr=ReleaseTrigger(basket);hits=[]
 for t,row in enumerate(rows):
  prev=None if t==0 else rows[t-1]['executed_action'][7]
  if tr.observe(t,prev,row['gripper_qpos'],row['tcp_pos']):hits.append(t)
 entries=[int(x['step']) for x in m['basket_entries']]
 pairs=[]
 for i,entry in enumerate(entries):
  nxt=entries[i+1] if i+1<len(entries) else len(rows)
  matched=[t for t in hits if entry<=t<nxt]
  pairs.append({'entry':entry,'trigger':matched[0] if len(matched)==1 else None,'lag':matched[0]-entry if len(matched)==1 else None,'matches':len(matched)})
 result={'episode':ep['global_episode'],'split':split[ep['global_episode']],'events':len(entries),'triggers':hits,'pairs':pairs,'complete':len(hits)==len(entries) and all(x['matches']==1 and 0<=x['lag']<=10 for x in pairs)};results.append(result)
save('release_expert_replay.json',results);save('input_manifest.json',inputs)
summary={'episodes':len(results),'expected_events':sum(r['events'] for r in results),'triggers':sum(len(r['triggers']) for r in results),'complete_episodes':sum(r['complete'] for r in results),'lag_histogram':dict(Counter(p['lag'] for r in results for p in r['pairs'])),'previous_four_misses':{str(i):next(r for r in results if r['episode']==i) for i in [106,155,185,191]},'by_split':{s:{'episodes':sum(r['split']==s for r in results),'events':sum(r['events'] for r in results if r['split']==s),'complete':all(r['complete'] for r in results if r['split']==s)} for s in ['train','holdout']}}
save('cpu_summary.json',summary);print(json.dumps(summary),flush=True)
assert all(r['complete'] for r in results), 'trigger acceptance failed; no threshold tuning on holdout'
# Allowed failure records only; no reads of 232 or 1197.
failed=[]
for name in ['train_hold7','train_hold37','train_policy7','train_early37']:
 meta=json.loads((ROOT/f'runs/harvestmem_v3_S2_count_event_train_20261117/data/{name}/metadata.json').read_text());src=Path(meta['source']);trace=[json.loads(x) for x in (src/'trace.jsonl').read_text().splitlines()]
 chunks=[json.loads(x) for x in (src/'filter_trace.jsonl').read_text().splitlines()];commands=[1.]*30
 for row in chunks:commands.extend(np.asarray(row['executed_actions'])[:,7].tolist())
 assert len(commands)>=len(trace)-1,(name,len(commands),len(trace))
 tr=ReleaseTrigger({'center':[-.06,-.34,.15],'inner_half':.09,'height':.12});hits=[]
 for t,row in enumerate(trace):
  if tr.observe(t,None if t==0 else commands[t-1],row['gripper_qpos'],row['tcp_pos']):hits.append({'t':t,'audit_count':row['n_in_basket']})
 failed.append({'name':name,'source':str(src),'frames':len(trace),'triggered_attempts':hits,'count_written_by_trigger':False})
save('release_failure_replay.json',failed);print('CPU_ACCEPT_COMPLETE',flush=True)
