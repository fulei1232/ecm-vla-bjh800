"""Exact action replay of an already-recorded episode, for count supervision only."""
import argparse,hashlib,json
import numpy as np
from settings import *
from eval_episode import make_env,_front_wrist_state,_instruction_selfcheck,GUARD
from memory_management.fruit_rescue_platform import guard_v2

def main():
 p=argparse.ArgumentParser();p.add_argument('case',choices=REPLAYS);a=p.parse_args()
 arm,mode,seed,split=REPLAYS[a.case];source=OLD/f'closed_loop/{arm}/{mode}/seed{seed}'
 result=json.loads((source/'result.json').read_text());end=result['steps']
 logs=list(map(json.loads,(source/'filter_trace.jsonl').read_text().splitlines()))
 trace={x['timestep']:x for x in map(json.loads,(source/'trace.jsonl').read_text().splitlines())}
 queries={x['memory_audit']['current_step']:x for x in logs}
 commands=np.asarray([v for x in logs for v in x['executed_actions']],dtype=np.float32)
 _instruction_selfcheck();env,_=make_env('count');obs,_=env.reset(seed=4100000);u=env.unwrapped
 front,wrist,state=_front_wrist_state(u,obs);hold=np.r_[state[:7],1.].astype(np.float32)
 images=[];wrists=[];states=[];counts=[];ready=[];checks=[];qerror=0.;tcperror=0.
 try:
  for t in range(end+1):
   row=trace[t];truth=sum(f['in_basket'] and f['present'] and not f['wind_detached'] for f in row['fruits'])
   assert truth==row['n_in_basket']==int(u.in_basket().sum()) and truth in [0,1,2]
   counts.append(truth);images.append(front.copy());wrists.append(wrist.copy());states.append(state.copy())
   ready.append(row['rest_error_rad']<=.05 and row['speed_rad_s']<=.05 and min(row['gripper_qpos'])>=.03 and not row['grasped'])
   qerror=max(qerror,float(abs(state[:7]-np.asarray(row['joint_qpos'])).max()))
   tcperror=max(tcperror,float(abs(u.agent.tcp_pose.p[0].cpu().numpy()-np.asarray(row['tcp_pos'])).max()))
   if t in queries:
    h=hashlib.sha256(front.tobytes()+wrist.tobytes()+state.tobytes()).hexdigest();checks.append(h==queries[t]['memory_audit']['current_input_sha256'])
   if t==end:break
   command=hold if t<30 else guard_v2(commands[t-30],u.agent.robot.get_qpos()[0].cpu().numpy(),GUARD)[0].astype(np.float32)
   obs,*_=env.step(command);front,wrist,state=_front_wrist_state(u,obs)
   if t%400==0:print(a.case,t,flush=True)
 finally:env.close()
 assert qerror==0 and tcperror==0 and all(checks),(qerror,tcperror,sum(checks),len(checks))
 dest=R/'data'/a.case;dest.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(dest/'raw.npz',image=np.asarray(images),wrist_image=np.asarray(wrists),state=np.asarray(states))
 for name,data in [('states',states),('counts',counts),('ready',ready)]:np.save(dest/f'{name}.npy',np.asarray(data))
 metadata={'name':a.case,'split':split,'source':str(source),'frames':len(states),'source_kind':'existing_policy_trace','actions_used_for_supervision':False,
           'count_label_mismatches':0,'max_joint_error':qerror,'max_tcp_error':tcperror,'exact_input_hashes':sum(checks),'queries':len(checks),
           'count_histogram':np.bincount(counts,minlength=3).tolist(),'raw_source':str(dest/'raw.npz'),'policy_seed':seed}
 (dest/'metadata.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata),flush=True)
if __name__=='__main__':main()
