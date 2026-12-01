"""Generate independent continue/stop expert actions from identical physical anchors."""
import argparse
from simulation import *
from fruit_picking.solver import FruitPickSolver,PRE_GRASP,horizontal_grasp_pose,OPEN
from fruit_picking.canonical_solver import configure

p=argparse.ArgumentParser();p.add_argument('--split',choices=['train','holdout'],default='train')
p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);args=p.parse_args()
spec=json.loads((RUN/'protocol.json').read_text())
if args.split=='holdout':assert json.loads((RUN/'train_pass.json').read_text())['passed']

class Complete(Exception):pass

def generate(env,row,k):
    anchor,rest_tcp,rest_q,original=replay(env,row)
    trace=[];measure=None;u=env.unwrapped
    def emit(command,labels=None):
        nonlocal measure
        trace.append(step(env,command))
        assert not trace[-1]['terminated'] and not trace[-1]['truncated'],('teacher_ended',row,k)
        if len(trace)==16:measure=classify(u,anchor,rest_tcp,rest_q)
        if len(trace)==20:raise Complete()
        return None
    try:
        try:
            if k==9:
                candidates=[(int(u.slot_of[i]),u.fruit_positions()[i].tolist()) for i in np.flatnonzero(u.hanging())]
                slot=next_target(candidates);assert slot is not None
                actor=u.hanging_slot[slot];assert actor is not None and not bool(u._grasped())
                solver=FruitPickSolver(env,emit,ik_mode='canonical_v31',ik_seed=0,ik_candidates=64)
                configure(solver,{'settle_steps':2});fruit=u.fruit_positions()[actor]
                approach=np.r_[fruit[:2],0.];approach/=np.linalg.norm(approach[:2])
                pre=horizontal_grasp_pose(fruit-PRE_GRASP*approach,approach)
                solver.refresh_obstacles(skip=(actor,));solver.gripper=OPEN
                solver.move(pre,dict(subgoal=f'paired teacher continue slot {slot}',target=actor,phase='reach'))
                while len(trace)<20:emit(np.r_[u.agent.robot.get_qpos()[0].cpu().numpy()[:7],1.])
            else:
                current=np.asarray(anchor['q'][:7]);delta=rest_q[:7]-current
                n=max(1,int(np.ceil(np.max(abs(delta))/.01)))
                for i in range(20):emit(np.r_[current+min((i+1)/n,1.)*delta,1.])
        except Complete:pass
        assert len(trace)==20
        return dict(event_id=row['id'],input_k=k,expected='continue' if k==9 else 'stop',anchor=anchor,steps=trace,**measure)
    finally:u.get_obs=original

env,_=make_env('count')
try:
    for row in spec[args.split][args.shard::args.shards]:
        path=RUN/'teachers'/f"event_{row['id']:04d}.json"
        assert not path.exists(),path
        pair=[generate(env,row,k) for k in [9,10]]
        assert pair[0]['anchor']==pair[1]['anchor']
        write_json(path,dict(row=row,pair=pair,exact_anchor=True,all_correct=all(x['signal']==x['expected'] for x in pair)))
        print('TEACHER',row['id'],[(x['input_k'],x['signal'],x['away_m']) for x in pair],flush=True)
        assert all(x['signal']==x['expected'] for x in pair),('teacher_not_separated',row['id'])
finally:env.close()
