"""Matched expert-prefix restoration and count-blind fixed-window measurement."""
from common import *
import h5py
import numpy as np
from eval_episode import make_env,GUARD
from memory_management.fruit_rescue_platform import guard_v2
from memory_management.count_decision import DecisionController,next_target

episodes=json.loads((DATA/'meta/episodes.json').read_text())
replays={}

def facts(u):
    return dict(q=u.agent.robot.get_qpos()[0].cpu().numpy().tolist(),
        qvel=u.agent.robot.get_qvel()[0].cpu().numpy().tolist(),
        tcp=u.agent.tcp_pose.p[0].cpu().numpy().tolist(),
        fruit_positions=u.fruit_positions().tolist(),attached=list(map(bool,u.attached)),
        present=u.present.tolist(),wind_detached=list(map(bool,u.wind_detached)),
        timestep=int(u.control_steps),finish_streak=int(u.finish_streak),
        k=int((u.in_basket() & ~np.asarray(u.wind_detached,bool)).sum()))

def replay(env,row):
    ep=row['episode'];assert 0<=ep<200
    if ep not in replays:
        meta=episodes[ep];base=Path(meta['h5']).parent.parent
        manifest=json.loads((base/f"ep{meta['train_episode']}_manifest.json").read_text())
        gt=[json.loads(l) for l in (base/manifest['gt']).read_text().splitlines()]
        replays[ep]=(meta,gt)
    meta,gt=replays[ep]
    env.reset(seed=row['seed']);u=env.unwrapped
    original=u.get_obs;u.get_obs=lambda *a,**kw:{}
    rest_tcp=np.asarray(facts(u)['tcp']);rest_q=np.asarray(u.agent.keyframes['rest'].qpos)
    try:
        for prior in gt[:row['t']]:
            _,_,term,trunc,_=env.step(np.asarray(prior['executed_action'],np.float32))
            assert not bool(term) and not bool(trunc)
        anchor=facts(u)
        with h5py.File(meta['h5'],'r') as h:
            q=np.asarray(h[f"episode_{meta['h5_episode']}/timestep_{row['t']}/obs/joint_state"])
        assert np.max(abs(np.asarray(anchor['q'])[:7]-q[:7]))<1e-6
        reference=gt[row['t']]
        assert np.max(abs(np.asarray(anchor['tcp'])-reference['tcp_pos']))<1e-6
        assert np.max(abs(np.asarray(anchor['fruit_positions'])-np.asarray([f['pos'] for f in reference['fruits']])))<1e-6
        assert int(u.layout.n_pick)==row['N'] and anchor['k']==row['k']
        return anchor,rest_tcp,rest_q,original
    except BaseException:
        u.get_obs=original
        raise

def classify(u,anchor,rest_tcp,rest_q):
    now=facts(u)
    candidates=[(int(u.slot_of[i]),u.fruit_positions()[i].tolist()) for i in np.flatnonzero(u.hanging())]
    c=DecisionController(u.layout.basket,rest_tcp,rest_q)
    c.phase='decision';c.window_start=anchor['timestep'];c.window_tcp=np.asarray(anchor['tcp'])
    c.last_t=c.trigger.last_t=int(u.control_steps)-1
    signal=c.observe(int(u.control_steps),1.,now['q'][7:9],now['tcp'],now['q'],candidates)['signal']
    away=np.linalg.norm(np.asarray(now['tcp'])-rest_tcp)-np.linalg.norm(np.asarray(anchor['tcp'])-rest_tcp)
    return dict(signal=signal,away_m=float(away),near_rest=bool(np.max(abs(np.asarray(now['q'])[:7]-rest_q[:7]))<=.05))

def step(env,command):
    u=env.unwrapped
    q=u.agent.robot.get_qpos()[0].cpu().numpy()
    actual,guard=guard_v2(np.asarray(command,np.float32),q,GUARD)
    actual=np.asarray(actual,np.float32)
    _,_,term,trunc,info=env.step(actual)
    return dict(command=actual.tolist(),guard_clipped=bool(guard['guard_clipped']),
                guard_projection=bool(guard['guard_projection']),feedback=facts(u),
                terminated=bool(term),truncated=bool(trunc),reason=info.get('v2_reason'))

def execute(env,row,commands):
    anchor,rest_tcp,rest_q,original=replay(env,row)
    try:
        trace=[]
        for command in commands[:16]:
            trace.append(step(env,command))
            if trace[-1]['terminated'] or trace[-1]['truncated']:break
        measure=classify(env.unwrapped,anchor,rest_tcp,rest_q) if len(trace)==16 else {'signal':'shortened_window'}
        return dict(anchor=anchor,steps=trace,**measure)
    finally:env.unwrapped.get_obs=original
