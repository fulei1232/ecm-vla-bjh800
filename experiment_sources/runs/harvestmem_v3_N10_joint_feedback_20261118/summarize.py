"""Extract reported results from existing strict case receipts and physical steps."""
import json
from pathlib import Path
import hashlib

run = Path(__file__).resolve().parent
prev = run.parent / 'harvestmem_v3_N10_recovery_20261118'
def read(path):
    return json.loads(path.read_text())

protocol = read(run/'protocol.json')
assert read(run/'status.json')['phase'] == 'complete'
qualified = read(run/'train_pass.json')['qualified']
out = dict(protocol=protocol, qualified=qualified, training={}, evals={}, historical={})
rest = protocol['rest']

def evaluation(folder):
    summary = read(folder/'summary.json')
    receipt = read(folder/'server_integrity.json')
    assert receipt['base_before'] == receipt['base_after'] and receipt['adapter_memory_unchanged']
    assert summary['adapter_sha256'] == receipt['adapter_sha256']
    cases = []
    for pair in summary['pairs']:
        a,b = pair['k9'],pair['k10']
        assert a['anchor']==b['anchor'] and pair['strict_success']==(a['strict_success'] and b['strict_success'])
        assert all(x['error'] is None for x in (a,b))
        physical = a['physical_k']==9
        if physical and a['strict_success']:
            assert a['end']=='next_pick_delivered' and len(a['new_detached'])==1
            assert max(a['delivery_streak'].values())>=2
        if b['strict_success']:
            assert b['first_signal']=='stop' and b['max_finish_streak']==40 and b['native_info']['v2_reason']=='finish_signal'
        case=dict(event=b['event_id'],seed=b['noise_seed'],physical_k=a['physical_k'],pair=pair['strict_success'],
            continue_signal=a['first_signal'],continue_end=a['end'],continue_success=a['strict_success'],continue_steps=a['steps'],
            new_detached=a['new_detached'],delivery_streak=a['delivery_streak'],stop_signal=b['first_signal'],stop_end=b['end'],
            stop_success=b['strict_success'],stop_steps=b['steps'],hold=b['max_finish_streak'])
        if b['event_id'] in (917,918):
            trace=folder/'cases'/f"pair_{pair['pair_id']:03d}_k10"/'steps.jsonl'
            steps=[json.loads(line) for line in trace.open()]
            assert len(steps)==b['steps'] and max(s['finish_streak'] for s in steps)==case['hold']
            errors=[[float(q)-r for q,r in zip(s['q'][:7],rest)] for s in steps]
            inside=[max(map(abs,err))<=.05 for err in errors]
            case.update(position_ok=sum(inside),speed_ok=sum(max(map(abs,s['qvel'][:7]))<=.05 for s in steps),
                first_position=next((i+1 for i,x in enumerate(inside) if x),None),
                first_hold=next((i+1 for i,x in enumerate(steps) if x['finish_streak']),None),
                nearest=max(map(abs,min(errors,key=lambda e:max(map(abs,e))))),
                outside=[sum(abs(e[j])>.05 for e in errors) for j in range(7)],
                errors_at={i:errors[i-1] for i in (16,32,64) if i<=len(errors)},trace_sha=hashlib.sha256(trace.read_bytes()).hexdigest())
        cases.append(case)
    assert summary['passed']==all(c['pair'] for c in cases)
    return dict(per_seed=summary['per_seed'],cases=cases,sha256=summary['adapter_sha256'],passed=summary['passed'])

out['historical']=evaluation(prev/'evals/recovery_400_train_gate')
for arm in protocol['arms']:
    folder=run/'evals'/f'{arm}_400_train_gate'
    tr=read(run/'results'/f'{arm}_400_training.json')
    out['training'][arm]={k:tr[k] for k in ('updates','initial_sha256','checkpoint_sha256','base_after','samples_sha256','order_sha256','exposures','kernel_norm','state_swap_normalized_max','zero_init_exact','gate_off_exact','gate_off_swap_exact','physical_state_checked')}
    fit=read(run/'results'/f'{arm}_400_teacher_fit.json')
    rows=[r for r in fit['rows'] if r.get('source')=='actual_deviation' and r['event'] in (917,918)]
    out['training'][arm]['recovery_teacher_mae_917918']=sum(r['mean_joint_error'] for r in rows)/len(rows)
    out['evals'][arm]={'train':evaluation(folder)}
    h=run/'evals'/f'{arm}_400_holdout_gate'
    assert h.exists()==(arm in qualified)
    if h.exists():out['evals'][arm]['holdout']=evaluation(h)
    assert out['evals'][arm]['train']['passed']==(arm in qualified)
assert out['training']['control']['order_sha256']==out['training']['feedback']['order_sha256']
(run/'result.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
