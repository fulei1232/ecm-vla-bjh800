"""Audit causal interventions, native completion, issued actions and unchanged baseline."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
RUN=Path(__file__).resolve().parent
OLD=RUN.parent/'harvestmem_v3_S2_count_stable_v2_20261116'
spec=json.loads((RUN/'predeclared.json').read_text())
rows=[];first_inputs={};baseline_diffs=[]
for mode in spec['conditions']:
    audits=[json.loads(s) for s in (RUN/mode/'memory_audit.jsonl').read_text().splitlines()]
    # The full server also runs matched probes afterwards; only the first six episode segments are closed-loop.
    segments=[]
    for a in audits:
        if a['step']==30 and (not segments or a['seed']!=segments[-1][0]['seed'] or segments[-1][-1]['step']>30):segments.append([])
        if len(segments)>len(spec['policy_seeds']):break
        if segments:segments[-1].append(a)
    # Closed-loop query counts give exact boundaries even when a probe follows without a reset marker.
    start=0
    for seed in spec['policy_seeds']:
        folder=RUN/mode/f'seed{seed}'
        record=[json.loads(x) for x in (folder/'filter_trace.jsonl').read_text().splitlines()]
        mem=audits[start:start+len(record)];start+=len(record)
        assert all(a['mode']==mode and a['seed']==seed for a in mem)
        assert [a['step'] for a in mem]==list(range(30,30+4*len(mem),4))
        first_inputs[(mode,seed)]=mem[0]['input_hashes']
        for a in mem:
            assert a['current_frame_unchanged'] and a['position_and_state_unchanged']
            b,c=a['before_hashes'],a['after_hashes']
            assert b['static_pos_emb']==c['static_pos_emb'] and b['static_state_emb']==c['static_state_emb']
            assert a['valid_tokens']==(16 if mode=='clear' else len(a['frames'])*16)
            if mode=='full':assert b==c
            if mode=='replace_zero':assert set(a['source_ids'])=={30}
            if mode=='tile_current':assert set(a['source_ids'])=={a['step']}
        previous=None;commands=[];err=0.
        for rec in record:
            assert rec['alpha']==.5 and rec['chunk']==4
            raw=np.asarray(rec['raw_actions']);issued=np.asarray(rec['executed_actions'])
            assert raw.shape==issued.shape==(4,8) and np.array_equal(raw[:,7],issued[:,7])
            if previous is None:previous=np.asarray(rec['current_joint_state'])
            for p,q in zip(raw,issued):
                previous=.5*p[:7]+.5*previous;err=max(err,float(abs(previous-q[:7]).max()))
            commands.extend(issued)
        assert err<2e-6
        acts=[json.loads(x) for x in (folder/'actions.jsonl').read_text().splitlines()]
        cmd_error=float(abs(np.asarray([r['action'] for r in acts])-np.asarray(commands[:len(acts)])).max())
        assert cmd_error<2e-6 and all(r['source']=='policy' for r in acts)
        trace=[json.loads(x) for x in (folder/'trace.jsonl').read_text().splitlines()]
        result=json.loads((folder/'result.json').read_text())
        robot_picked=lambda r:sum(f['attached'] and f['present'] and not f['wind_detached'] for f in r['fruits'])
        # Native trace uses attached for fruit detachment from tree (not current gripper grasp).
        success=result['outcome']=='success'
        if success:
            tail=trace[-40:]
            assert len(tail)==40 and [r['finish_streak'] for r in tail]==list(range(1,41))
            assert trace[-1]['n_in_basket']==2
            assert all(r['rest_error_rad']<=.05 and r['speed_rad_s']<=.05
                       and r['lamp_green'] and not r['grasped'] and min(r['gripper_qpos'])>=.03 for r in tail)
        row={'mode':mode,'seed':seed,'queries':len(mem),'outcome':result['outcome'],'reason':result['reason'],
             'steps':result['steps'],'final_basket':result['n_in_basket'],
             'max_robot_picked':max(robot_picked(r) for r in trace),
             'max_finish_streak':max(r['finish_streak'] for r in trace),
             'native_success_verified':success,'filter_max_error':err,'command_max_error':cmd_error,
             'guard_clipped_steps':sum(r['guard_clipped'] for r in acts),'guard_projection_steps':sum(r['guard_projection'] for r in acts)}
        rows.append(row)
        if mode=='full':
            prev=OLD/('after' if seed>=1000 else 'verify')/f'seed{seed}'
            old=[json.loads(s) for s in (prev/'filter_trace.jsonl').read_text().splitlines()]
            delta=max(float(abs(np.asarray(a['raw_actions'])-np.asarray(b['raw_actions'])).max()) for a,b in zip(old,record))
            baseline_diffs.append({'seed':seed,'old_queries':len(old),'new_queries':len(record),
                'first_query_raw_max_delta':float(abs(np.asarray(old[0]['raw_actions'])-np.asarray(record[0]['raw_actions'])).max()),
                'paired_query_raw_max_delta':delta,'exact_match':len(old)==len(record) and delta==0})
for seed in spec['policy_seeds']:
    assert all(first_inputs[m,seed]==first_inputs['full',seed] for m in spec['conditions'])
for path,d in json.loads((RUN/'source_hashes.json').read_text()).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==d
probe=json.loads((RUN/'matched_probe_corrected.json').read_text());assert len(probe)==84
assert all(r['first4_joint_max_change_vs_full']==0 for r in probe if r['mode']=='full_repeat')
report={'rows':rows,'full_comparison_with_previous_run':baseline_diffs,'first_current_observation_equal_across_conditions':True,
        'protected_source_hashes_passed':True,'matched_probe_calls':len(probe),'matched_input_and_repeated_full_assertions_passed':True}
(RUN/'audit_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
