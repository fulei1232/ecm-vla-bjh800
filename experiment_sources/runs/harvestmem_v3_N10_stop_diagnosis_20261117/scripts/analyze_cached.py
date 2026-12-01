"""Read-only anatomy of all sixty original stopping traces."""
import json
from pathlib import Path
from collections import Counter
import numpy as np

root=Path('/media/fulei/fuleivla/ecm_vla/runs/harvestmem_v3_N10_closedloop_20261117')
rest=np.asarray([-1.7306,-.5484,-.0061,2.0666,-.181,.0534,-1.3933])
cases=[];breaks=[];queries=[]
total=Counter();joints=np.zeros(7,int);velocities=np.zeros(7,int)
for path in sorted((root/'cases').glob('*_k10/result.json')):
    result=json.loads(path.read_text());rows=[json.loads(l) for l in (path.parent/'steps.jsonl').read_text().splitlines()]
    assert len(rows)==result['steps']
    assert [r['relative_t'] for r in rows]==list(range(1,len(rows)+1))
    q=np.asarray([r['q'][:7] for r in rows]);vel=np.asarray([r['qvel'][:7] for r in rows])
    cmd=np.asarray([r['command'][:7] for r in rows]);executed=np.asarray([r['executed'][:7] for r in rows])
    error=abs(q-rest);pose=(error<=.05).all(1);speed=(abs(vel)<=.05).all(1)
    fingers=np.asarray([min(r['q'][7:9])>=.03 for r in rows]);hold=np.asarray([r['finish_streak'] for r in rows])
    joints+=(error>.05).sum(0);velocities+=(abs(vel)>.05).sum(0)
    flags=dict(frames=len(rows),pose_ok=int(pose.sum()),speed_ok=int(speed.sum()),fingers_ok=int(fingers.sum()),
        pose_and_speed=int((pose&speed).sum()),pose_bad_speed_ok=int((~pose&speed).sum()),pose_ok_speed_bad=int((pose&~speed).sum()),
        both_bad=int((~pose&~speed).sum()))
    total.update(flags)
    query_steps={x['query']:x['t']-result['anchor']['timestep']+1 for x in result['queries']}
    for i in range(1,len(rows)):
        if hold[i-1]>0 and hold[i]==0:
            offset=rows[i]['relative_t']-query_steps[rows[i]['query']]
            reasons=[]
            if not pose[i]:reasons.append('pose')
            if not speed[i]:reasons.append('speed')
            if not fingers[i]:reasons.append('fingers')
            breaks.append(dict(pair_id=result['pair_id'],event_id=result['event_id'],seed=result['noise_seed'],step=i+1,
                previous_streak=int(hold[i-1]),query_offset=offset,reasons=reasons or ['other_native_condition'],
                joint_error_max=float(error[i].max()),speed_max=float(abs(vel[i]).max()),
                command_jump_max=float(abs(executed[i]-executed[i-1]).max())))
    for query_id in sorted({r['query'] for r in rows}):
        ids=[i for i,r in enumerate(rows) if r['query']==query_id];a,b=ids[0],ids[-1]
        start=np.asarray(result['anchor']['q'][:7]) if a==0 else q[a-1]
        target=cmd[b];goal=rest-start;delta=target-start
        queries.append(dict(pair_id=result['pair_id'],event_id=result['event_id'],seed=result['noise_seed'],query=query_id,
            start_step=a+1,steps=len(ids),start_q=start.tolist(),last_command=target.tolist(),
            actual_delta=(q[b]-start).tolist(),command_delta=delta.tolist(),goal_delta=goal.tolist(),
            outward=bool(np.dot(delta,goal)<0),start_error_l2=float(np.linalg.norm(goal)),
            target_error_l2=float(np.linalg.norm(target-rest)),target_pose_ok=bool(abs(target-rest).max()<=.05)))
    clipped=[i+1 for i,r in enumerate(rows) if r['guard']['guard_clipped']]
    post_bad=[i+1 for i in range(16,len(rows)) if not pose[i]]
    cases.append(dict(pair_id=result['pair_id'],event_id=result['event_id'],seed=result['noise_seed'],end=result['end'],success=result['behavior_success'],
        steps=len(rows),max_hold=int(hold.max()),frames=flags,
        joint_outside_frames=(error>.05).sum(0).tolist(),velocity_outside_frames=(abs(vel)>.05).sum(0).tolist(),
        tracking_mae=abs(q-executed).mean(0).tolist(),first_clip=clipped[0] if clipped else None,
        first_post16_pose_violation=post_bad[0] if post_bad else None,
        last_command16_pose_ok=bool(abs(cmd[15]-rest).max()<=.05),
        q16_error=(q[15]-rest).tolist(),command16_error=(cmd[15]-rest).tolist()))
assert len(cases)==60 and total['frames']==11151
post=[q for q in queries if q['query']>0]
summary=dict(cases=60,frames=dict(total),joint_outside_frames=joints.tolist(),velocity_outside_frames=velocities.tolist(),
    holding_breaks=len(breaks),breaks_first4_of_query=sum(b['query_offset']<4 for b in breaks),
    break_causes=dict(Counter('+'.join(b['reasons']) for b in breaks)),
    frame_fraction_first4=sum(min(4,q['steps']) for q in queries)/total['frames'],
    failed_cases_without_any_clip=sum(not c['success'] and c['first_clip'] is None for c in cases),
    clip_cases=sum(c['first_clip'] is not None for c in cases),
    post16_pose_violation_precedes_first_clip=sum(c['first_clip'] is not None and c['first_post16_pose_violation'] is not None and c['first_post16_pose_violation']<c['first_clip'] for c in cases),
    command16_within_pose_tolerance=sum(c['last_command16_pose_ok'] for c in cases),
    later_queries=len(post),later_queries_outward=sum(q['outward'] for q in post),
    later_queries_target_farther=sum(q['target_error_l2']>q['start_error_l2'] for q in post))
print(json.dumps(dict(summary=summary,cases=cases,holding_breaks=breaks,queries=queries),ensure_ascii=False))
