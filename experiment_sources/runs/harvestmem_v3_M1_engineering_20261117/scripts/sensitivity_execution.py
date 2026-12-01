"""Six existing expert anchors, four-action open-loop parity only; not task closed-loop."""
import sys,json,time
from pathlib import Path
import numpy as np,h5py
ROOT=Path('/media/fulei/fuleivla/ecm_vla');OUT=ROOT/'runs/harvestmem_v3_M1_engineering_20261117';sys.path[:0]=[str(ROOT/'scripts/harvestmem_v3'),str(ROOT/'src'),str(ROOT)]
from eval_episode import make_env,GUARD
from memory_management.fruit_rescue_platform import guard_v2
p=OUT/'synthetic_decision_actions.npz';data=np.load(p);meta=json.loads((ROOT/'data/harvestmem_v3_dataset_20261110/meta/episodes.json').read_text())[0];base=Path(meta['h5']).parent.parent;m=json.loads((base/'ep0_manifest.json').read_text());rows=[json.loads(x) for x in (base/m['gt']).read_text().splitlines()]
with h5py.File(meta['h5'],'r') as h:expected_q=np.stack([np.asarray(h[f'episode_0/timestep_{t}/obs/joint_state']) for t in range(len(rows))])
result={'kind':'synthetic_count_intervention_four_action_open_loop_connectivity_not_semantic_success','seed':4100000,'new_policy_actions_per_case':4,'optimizer_updates':0,'scene_or_end_changes':False,'cases':[]}
for i,t in enumerate(data['times'][::2]):
 t=int(t);paired={}
 for mode in ['k1','k2']:
  index=2*i+(mode=='k2')
  env,budget=make_env('count')
  try:
   env.reset(seed=4100000);u=env.unwrapped
   for prior in rows[:t]:env.step(np.asarray(prior['executed_action'],np.float32))
   q=u.agent.robot.get_qpos()[0].cpu().numpy();tcp=u.agent.tcp_pose.p[0].cpu().numpy();qe=float(np.max(abs(q[:7]-expected_q[t][:7])));te=float(np.max(abs(tcp-np.asarray(rows[t]['tcp_pos']))));assert qe<1e-6 and te<1e-6,(t,qe,te)
   trace=[]
   for j,action in enumerate(data['actions'][index,:4]):
    before=u.agent.robot.get_qpos()[0].cpu().numpy().copy();actual,clipping=guard_v2(action,before,GUARD);actual=np.asarray(actual,np.float32);_,_,term,trunc,info=env.step(actual)
    q=u.agent.robot.get_qpos()[0].cpu().numpy();tcp=u.agent.tcp_pose.p[0].cpu().numpy()
    trace.append({'command_t':int(u.control_steps)-1,'observation_t':int(u.control_steps),'chunk_index':j,'normalized8':data['normalized'][index,j,:8].tolist(),'absolute8':np.asarray(action).tolist(),'actual_command8':actual.tolist(),'guard_clipped':bool(clipping['guard_clipped']),'guard_projection':bool(clipping['guard_projection']),'measured_joint7':q[:7].tolist(),'measured_fingers2':q[7:9].tolist(),'measured_tcp3':tcp.tolist(),'joint_motion_max':float(np.max(abs(q[:7]-before[:7]))),'terminated':bool(term),'truncated':bool(trunc)})
    if bool(term) or bool(trunc):break
   paired[mode]={'anchor_joint_max_error':qe,'anchor_tcp_max_error':te,'executed_count':len(trace),'steps':trace}
  finally:env.close()
 diffs={key:float(np.max(abs(np.array([x[key] for x in paired['k1']['steps']])-np.array([x[key] for x in paired['k2']['steps']])))) for key in ['actual_command8','measured_joint7','measured_fingers2','measured_tcp3']};result['cases'].append({'t':t,'k_pair':[1,2],'max_differences':diffs,**paired});(OUT/'sensitivity_execution.json').write_text(json.dumps(result,indent=2));print('SENSITIVITY_EXEC_CASE',t,diffs,flush=True);assert diffs['actual_command8']>0
result['complete']=True;(OUT/'sensitivity_execution.json').write_text(json.dumps(result,indent=2));print('SENSITIVITY_EXEC_COMPLETE',flush=True)
