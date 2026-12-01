import argparse,pickle
from simulation import *
from eval_episode import _front_wrist_state
from fruit_picking.solver import FruitPickSolver,PRE_GRASP,horizontal_grasp_pose,OPEN
from fruit_picking.canonical_solver import configure
from memory_management.count_decision import ReleaseTrigger

parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int,required=True);parser.add_argument('--workers',type=int,default=4);parser.add_argument('--rows',type=Path);args=parser.parse_args()
spec=json.loads((RUN/'protocol.json').read_text())
class Complete(Exception):pass

def continuation(env,row):
    anchor,rest_tcp,rest_q,original=replay(env,row);u=env.unwrapped;trace=[];measure=None
    def emit(command,labels=None):
        nonlocal measure
        trace.append(step(env,command))
        if len(trace)==16:measure=classify(u,anchor,rest_tcp,rest_q)
        if trace[-1]['terminated'] or trace[-1]['truncated'] or len(trace)==20:raise Complete()
    try:
        try:
            candidates=[(int(u.slot_of[i]),u.fruit_positions()[i].tolist()) for i in np.flatnonzero(u.hanging())]
            slot=next_target(candidates);assert slot is not None
            actor=u.hanging_slot[slot];assert actor is not None and not bool(u._grasped())
            solver=FruitPickSolver(env,emit,ik_mode='canonical_v31',ik_seed=0,ik_candidates=64)
            configure(solver,{'settle_steps':2});fruit=u.fruit_positions()[actor]
            approach=np.r_[fruit[:2],0.];approach/=np.linalg.norm(approach[:2])
            pre=horizontal_grasp_pose(fruit-PRE_GRASP*approach,approach)
            solver.refresh_obstacles(skip=(actor,));solver.gripper=OPEN
            solver.move(pre,dict(subgoal=f'scale continue slot {slot}',target=actor,phase='reach'))
            while len(trace)<20:emit(np.r_[u.agent.robot.get_qpos()[0].cpu().numpy()[:7],1.])
        except Complete:pass
        return dict(anchor=anchor,steps=trace,measure=measure,usable=len(trace)==20 and measure['signal']=='continue')
    finally:u.get_obs=original

def stopping(env,row,path):
    anchor,rest_tcp,rest_q,original=replay(env,row);u=env.unwrapped;u.get_obs=original
    assert (u.v2_spec.finish_hold_steps,u.v2_spec.rest_joint_tolerance_rad,u.v2_spec.static_velocity_rad_s,u.v2_spec.open_finger_min_m,u.v2_spec.budget)==(40,.05,.05,.03,2800)
    front,wrist,state=_front_wrist_state(u,u.get_obs());images=[front];wrists=[wrist];states=[state];trace=[]
    current=np.asarray(anchor['q'][:7]);delta=rest_q[:7]-current;n=max(1,int(np.ceil(np.max(abs(delta))/.01)))
    for i in range(u.v2_spec.budget-anchor['timestep']):
        trace.append(step(env,np.r_[current+min((i+1)/n,1.)*delta,1.]))
        front,wrist,state=_front_wrist_state(u,u.get_obs());images.append(front);wrists.append(wrist);states.append(state)
        if trace[-1]['terminated'] or trace[-1]['truncated']:break
    usable=trace[-1]['reason']=='finish_signal' and trace[-1]['feedback']['finish_streak']==40
    assert all(s['feedback']['k']==anchor['k'] and s['feedback']['attached']==anchor['attached'] for s in trace)
    np.savez_compressed(path,front=np.stack(images),wrist=np.stack(wrists),state=np.stack(states))
    return dict(anchor=anchor,steps=trace,native_finish=usable,frames_sha256=sha(path))

def empty_release(env,row):
    anchor,_,_,original=replay(env,row);u=env.unwrapped;trigger=ReleaseTrigger(u.layout.basket);trigger.last_t=anchor['timestep']
    trace=[];released=[];q=np.asarray(anchor['q'][:7])
    try:
        for i in range(32):
            command=np.r_[q,-1. if i<16 else 1.]
            s=step(env,command);f=s['feedback'];event=trigger.observe(f['timestep'],float(s['command'][7]),f['q'][7:9],f['tcp'])
            trace.append(dict(t=f['timestep'],gripper=float(s['command'][7]),fingers=f['q'][7:9],tcp=f['tcp'],release=event))
            if event:released.append(i)
            assert f['k']==anchor['k'] and f['attached']==anchor['attached']
            if s['terminated'] or s['truncated']:break
        return dict(row=row,trace=trace,releases=released,label=0,label_source='train-only GT audit: no new fruit or basket change')
    finally:u.get_obs=original

env,_=make_env('count')
try:
    rows=json.loads(args.rows.read_text()) if args.rows else spec['train']
    for row in rows[args.worker::args.workers]:
        path=RUN/'teachers'/f"event_{row['id']:04d}.json"
        if path.exists():continue
        a=continuation(env,row);b=stopping(env,row,path.with_suffix('.npz'));assert a['anchor']==b['anchor']
        if row['k']==row['N']:
            write_json(RUN/'memory'/f"empty_{row['id']:04d}.json",empty_release(env,row))
        write_json(path,dict(row=row,continue_teacher=a,stop_teacher=b))
        print('TEACHER',row['id'],'N',row['N'],a['usable'],b['native_finish'],len(b['steps']),flush=True)
finally:env.close()
