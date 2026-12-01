"""Compare expert boundary anchors with observed native terminal-count releases."""
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path('/media/fulei/fuleivla/ecm_vla')
OLD = ROOT / 'runs/harvestmem_v3_M2_scale_20261118'
RUN = ROOT / 'runs/harvestmem_v3_M2_native_stop_20261119'


def read(path):
    return json.loads(path.read_text())


def describe(values):
    if not values:
        return None
    s = sorted(values)
    return dict(n=len(s), min=s[0], median=(s[(len(s)-1)//2]+s[len(s)//2])/2, max=s[-1])


def analyze():
    spec = read(OLD/'protocol.json')
    rest = spec['rest'][:7]
    def state(q, v, tcp, t):
        errors = [abs(a-b) for a,b in zip(q[:7], rest)]
        return dict(t=t, remaining_budget=2800-t, q=q[:7], qvel=v[:7], tcp=tcp,
                    joint_error=errors, max_error=max(errors), max_speed=max(map(abs,v[:7])))
    paired = read(OLD/'evals/scale_fresh/summary.json')['pairs']
    full = read(OLD/'evals/full_task/summary.json')['episodes']
    pairs = read(OLD/'evals/full_task/protocol.json')['pairs']
    rows=[]
    for result in full:
        if result['count_source']!='oracle':
            continue
        pair=pairs[result['pair_id']]; row=pair['row']; n=row['N']
        folder=OLD/'fresh'/f"layout_{row['index']:02d}"
        capture=read(folder/'capture.json')
        a=capture['anchors'].get(str(n))
        trace=[json.loads(line) for line in (OLD/'evals/full_task/cases'/f"pair_{pair['pair_id']:03d}_k0/steps.jsonl").read_text().splitlines()]
        releases=[x for x in trace if x['true_count']==n and x['event']['release_complete']]
        record=dict(N=n, seed=row['seed'], noise_seed=pair['noise_seed'], end=result['end'], success=result['success'], max_hold=result['max_finish_streak'], reached_target=bool(releases))
        record['expert']=state(a['q'],a['qvel'],a['tcp'],a['timestep']) if a else None
        match=[p['stop_result'] for p in paired if p['stop_result']['event_id'] in [r['id'] for r in capture['rows'] if r['k']==n] and p['stop_result']['noise_seed']==pair['noise_seed']]
        record['paired_stop_success']=match[0]['strict_success'] if match else None
        if releases:
            x=releases[0];t=x['t'];record['model']=state(x['q'],x['qvel'],x['tcp'],t)
            queries=[q for q in result['queries'] if q['t']>=t and q['decision_active']]
            record['first_stop_query']=queries[0] if queries else None
            if a:
                record['joint_shift']=[x['q'][i]-a['q'][i] for i in range(7)]
                record['max_joint_shift']=max(map(abs,record['joint_shift']))
                record['tcp_shift_m']=math.dist(x['tcp'],a['tcp'])
            after=[s for s in trace if s['t']>t]
            qfails=Counter();vfails=Counter();command_fail=Counter()
            exits=[]
            for j,s in enumerate(after):
                for i in range(7):
                    if abs(s['q'][i]-rest[i])>.05:qfails[f'J{i+1}']+=1
                    if abs(s['qvel'][i])>.05:vfails[f'J{i+1}']+=1
                    if abs(s['executed'][i]-rest[i])>.05:command_fail[f'J{i+1}']+=1
                previous=after[j-1] if j else x
                if previous['finish_streak']>0 and s['finish_streak']==0:
                    exits.append(dict(t=s['t'],hold_before=previous['finish_streak'],q=s['q'][:7],qvel=s['qvel'][:7],command=s['executed'][:7],
                                      position_joints=[i+1 for i in range(7) if abs(s['q'][i]-rest[i])>.05],velocity_joints=[i+1 for i in range(7) if abs(s['qvel'][i])>.05]))
            record.update(position_violation_steps=dict(qfails),velocity_violation_steps=dict(vfails),command_outside_steps=dict(command_fail),hold_exits=exits[:12],steps_after_target=len(after))
        rows.append(record)
    matched=[r for r in rows if r.get('model') and r['expert']]
    summary=dict(full_episodes=len(rows),target_reached=sum(r['reached_target'] for r in rows),matched=len(matched),
                 paired_pass_but_full_fail=sum(r['paired_stop_success'] is True and not r['success'] for r in matched),
                 expert_max_error=describe([r['expert']['max_error'] for r in matched]),model_max_error=describe([r['model']['max_error'] for r in matched]),
                 expert_max_speed=describe([r['expert']['max_speed'] for r in matched]),model_max_speed=describe([r['model']['max_speed'] for r in matched]),
                 max_joint_shift=describe([r['max_joint_shift'] for r in matched]),tcp_shift_m=describe([r['tcp_shift_m'] for r in matched]),
                 expert_time=describe([r['expert']['t'] for r in matched]),model_time=describe([r['model']['t'] for r in matched]),
                 remaining_budget=describe([r['model']['remaining_budget'] for r in matched]),
                 post_target_position= dict(sum((Counter(r.get('position_violation_steps',{})) for r in rows),Counter())),
                 post_target_velocity= dict(sum((Counter(r.get('velocity_violation_steps',{})) for r in rows),Counter())))
    out=dict(summary=summary,rows=rows,scope='Existing heldout trajectories are diagnostic only. No heldout samples enter training. Position/velocity comparisons describe distribution shift; they do not establish neural causal attribution.')
    RUN.mkdir(parents=True,exist_ok=True)
    (RUN/'diagnosis.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(summary,indent=2))
    for r in rows:
        print(r['N'],r['noise_seed'],r['end'],'paired',r['paired_stop_success'],'hold',r['max_hold'],'expert/model maxerr',r['expert']['max_error'] if r['expert'] else None,r.get('model',{}).get('max_error'),'Jshift',r.get('joint_shift'))


if __name__=='__main__':
    analyze()
