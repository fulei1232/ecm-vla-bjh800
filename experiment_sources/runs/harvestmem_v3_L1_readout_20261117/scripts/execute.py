"""Actual 16-command windows from replayed expert prefixes; never change task clocks."""
import argparse
import json
import time
from common import *
import h5py
import numpy as np
from eval_episode import make_env, GUARD
from memory_management.fruit_rescue_platform import guard_v2
from memory_management.count_decision import DecisionController

parser=argparse.ArgumentParser()
parser.add_argument('--arm',choices=['baseline','mixed_N','single_N10'],default='baseline')
parser.add_argument('--shard',type=int,default=0)
parser.add_argument('--shards',type=int,default=4)
parser.add_argument('--selfcheck',action='store_true')
args=parser.parse_args()
episodes=json.loads((DATA/'meta/episodes.json').read_text())
data_cache={}

def replay_data(ep):
    if ep not in data_cache:
        assert 0<=ep<200
        meta=episodes[ep]
        base=Path(meta['h5']).parent.parent
        manifest=json.loads((base/f"ep{meta['train_episode']}_manifest.json").read_text())
        gt=[json.loads(x) for x in (base/manifest['gt']).read_text().splitlines()]
        with h5py.File(meta['h5'],'r') as h:
            group=h[f"episode_{meta['h5_episode']}"]
            q=np.stack([np.asarray(group[f'timestep_{t}/obs/joint_state']) for t in range(len(gt))])
        data_cache[ep]=(gt,q)
    return data_cache[ep]

def facts(u):
    return dict(q=u.agent.robot.get_qpos()[0].cpu().numpy().tolist(),
        qvel=u.agent.robot.get_qvel()[0].cpu().numpy().tolist(),
        tcp=u.agent.tcp_pose.p[0].cpu().numpy().tolist(),
        fruit_positions=u.fruit_positions().tolist(),
        attached=list(map(bool,u.attached)),present=u.present.tolist(),
        wind_detached=list(map(bool,u.wind_detached)),
        timestep=int(u.control_steps),finish_streak=int(u.finish_streak),
        k=int((u.in_basket() & ~np.asarray(u.wind_detached,bool)).sum()))

def run_case(env,request,commands,normalized,skip_images):
    gt,expected_q=replay_data(request['episode'])
    env.reset(seed=request['seed'])
    u=env.unwrapped
    original_get_obs=u.get_obs
    if skip_images:
        # These are fixed-action replays: no policy consumes newly rendered images.
        # Train-anchor parity below verifies suppressing unused rendering preserves physics.
        u.get_obs=lambda *a,**kw: {}
    try:
        rest_tcp=u.agent.tcp_pose.p[0].cpu().numpy().copy()
        rest_q=np.asarray(u.agent.keyframes['rest'].qpos).copy()
        t=request['t']
        for prior in gt[:t]:
            _,_,term,trunc,_=env.step(np.asarray(prior['executed_action'],np.float32))
            assert not bool(term) and not bool(trunc),('expert_prefix_ended',request)
        anchor=facts(u)
        qe=float(np.max(abs(np.asarray(anchor['q'])[:7]-expected_q[t,:7])))
        te=float(np.max(abs(np.asarray(anchor['tcp'])-np.asarray(gt[t]['tcp_pos']))))
        assert qe<1e-6 and te<1e-6,('anchor_replay_mismatch',request,qe,te)
        trace=[]
        info={}
        for j,command in enumerate(commands[:16]):
            before=u.agent.robot.get_qpos()[0].cpu().numpy().copy()
            actual,clipping=guard_v2(command,before,GUARD)
            actual=np.asarray(actual,np.float32)
            _,_,term,trunc,info=env.step(actual)
            now=facts(u)
            trace.append(dict(chunk_index=j,command_t=int(u.control_steps)-1,
                normalized8=normalized[j,:8].tolist(),absolute8=command.tolist(),
                actual_command8=actual.tolist(),guard_clipped=bool(clipping['guard_clipped']),
                guard_projection=bool(clipping['guard_projection']),
                joint_motion_max=float(np.max(abs(np.asarray(now['q'])[:7]-before[:7]))),
                terminated=bool(term),truncated=bool(trunc),feedback=now))
            if bool(term) or bool(trunc):break
        final=facts(u)
        c=DecisionController(u.layout.basket,rest_tcp,rest_q)
        c.phase='decision';c.window_start=t;c.window_tcp=np.asarray(anchor['tcp'])
        c.last_t=c.trigger.last_t=int(u.control_steps)-1
        candidates=[(int(u.slot_of[i]),u.fruit_positions()[i].tolist()) for i in np.flatnonzero(u.hanging())]
        signal='terminated_before_window'
        if len(trace)==16:
            signal=c.observe(int(u.control_steps),float(trace[-1]['actual_command8'][7]),
                final['q'][7:9],final['tcp'],final['q'],candidates)['signal']
        return dict(request_id=request['request_id'],event_id=request['id'],episode=request['episode'],
            t=t,N=request['N'],input_k=request.get('input_k',request['k']),prompt_N=request.get('prompt_N',request['N']),
            kinds=request.get('kinds',['selfcheck']),signal=signal,executed_count=len(trace),
            anchor_joint_max_error=qe,anchor_tcp_max_error=te,anchor=anchor,steps=trace,
            final_reason=info.get('v2_reason'),scene_or_end_changes=False)
    finally:
        u.get_obs=original_get_obs

if args.selfcheck:
    data=np.load(ENGINEERING/'paired_actions.npz')
    index=list(data['times']).index(163)
    request=dict(id=0,request_id=0,episode=0,seed=4100000,t=163,N=2,k=1)
    pair=[]
    timing=[]
    for skip in [False,True]:
        env,_=make_env('count')
        try:
            start=time.monotonic()
            pair.append(run_case(env,request,data['baseline'][index],data['normalized_baseline'][index],skip))
            timing.append(time.monotonic()-start)
        finally:env.close()
    exact=pair[0]==pair[1]
    write_json(RUN/'execution_render_selfcheck.json',dict(exact=exact,wall_s=timing,
        scope='train episode0 t163: full prefix plus 16 K0 commands; joint/velocity/TCP/fruit/count/finish clock/termination/guard all compared',cases=pair))
    assert exact,'Rendering bypass changed the matched execution; do not use it.'
    print('EXECUTION_SELF_CHECK',exact,timing,flush=True)
else:
    assert json.loads((RUN/'execution_render_selfcheck.json').read_text())['exact']
    meta=json.loads((RUN/f'{args.arm}_predictions.json').read_text())
    predictions=np.load(RUN/f'{args.arm}_predictions.npz')
    selected=[r for r in meta['requests'] if r['active'] and r['request_id']%args.shards==args.shard]
    path=RUN/f'{args.arm}_execution_{args.shard}.jsonl'
    assert not path.exists(), 'preserve existing execution records; no policy-result retries'
    env,_=make_env('count')
    started=time.monotonic()
    try:
        with path.open('w') as f:
            for count,req in enumerate(selected,1):
                rid=req['request_id']
                result=run_case(env,req,predictions['commands'][rid],predictions['normalized'][rid],True)
                f.write(json.dumps(result)+'\n');f.flush()
                if count%5==0 or count==1:
                    print('EXECUTED',args.arm,args.shard,count,len(selected),'elapsed',time.monotonic()-started,flush=True)
    finally:env.close()
    write_json(RUN/f'{args.arm}_execution_{args.shard}_complete.json',dict(complete=True,count=len(selected),wall_s=time.monotonic()-started))
