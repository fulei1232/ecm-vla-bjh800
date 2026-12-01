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
out['start_audit']=read(run/'start_audit.json')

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
            index=max(range(len(steps)),key=lambda j:steps[j]['finish_streak'])
            case['initial_hold']=b['anchor']['finish_streak']
            case['end_of_longest_hold']=index+1 if case['hold'] else None
            if case['hold'] and index+1<len(steps):
                after=steps[index+1]
                case['after_longest_hold']=dict(step=after['relative_t'],hold=after['finish_streak'],joint_error=errors[index+1],
                    velocity=after['qvel'][:7],finger_opening=after['q'][7:9])
            case.update(position_ok=sum(inside),speed_ok=sum(max(map(abs,s['qvel'][:7]))<=.05 for s in steps),
                first_position=next((i+1 for i,x in enumerate(inside) if x),None),
                first_hold=next((i+1 for i,x in enumerate(steps) if x['finish_streak']),None),
                nearest=max(map(abs,min(errors,key=lambda e:max(map(abs,e))))),
                outside=[sum(abs(e[j])>.05 for e in errors) for j in range(7)],
                errors_at={i:errors[i-1] for i in (16,32,64) if i<=len(errors)},trace_sha=hashlib.sha256(trace.read_bytes()).hexdigest())
        cases.append(case)
    assert summary['passed']==all(c['pair'] for c in cases)
    return dict(per_seed=summary['per_seed'],cases=cases,sha256=summary['adapter_sha256'],passed=summary['passed'])

control = Path(protocol['control_source'])
assert hashlib.sha256((control/'evals/control_400_train_gate/summary.json').read_bytes()).hexdigest() == protocol['control_eval_sha256']
out['historical']=evaluation(prev/'evals/recovery_400_train_gate')
out['evals']['l1']={'train':evaluation(control/'evals/control_400_train_gate')}
out['evals']['l2']={'train':evaluation(run/'evals/l2_400_train_gate')}
for arm, folder, prefix in [('l1',control,'control'),('l2',run,'l2')]:
    t=read(folder/'results'/f'{prefix}_400_training.json')
    out['training'][arm]={k:t[k] for k in ('updates','initial_sha256','checkpoint_sha256','base_after','samples_sha256','order_sha256','exposures','gate_off_exact','zero_init_exact')}
    out['training'][arm]['loss_first_last']=[t['log'][0]['loss'],t['log'][-1]['loss']]
    fit=read(folder/'results'/f'{prefix}_400_teacher_fit.json')
    rows=[r for r in fit['rows'] if r.get('source')=='actual_deviation' and r['event'] in (917,918)]
    out['training'][arm]['recovery_teacher_mae_917918']=sum(r['mean_joint_error'] for r in rows)/len(rows)
    if arm=='l2':
        out['training'][arm].update({k:t[k] for k in ('trainable','projection_updates','gate_off_command_windows','gate_off_command_rows')})
h=run/'evals/l2_400_holdout_gate'
assert h.exists()==('l2' in qualified)==out['evals']['l2']['train']['passed']
if h.exists():out['evals']['l2']['holdout']=evaluation(h)
for key in ('order_sha256','initial_sha256','updates','samples_sha256','exposures','base_after'):
    assert out['training']['l1'][key]==out['training']['l2'][key],key
for split in out['evals']['l2']:
    folder=run/'evals'/f'l2_400_{split}_gate'
    out['evals']['l2'][split]['routing']=read(folder/'server_integrity.json')['routes']
    out['evals']['l2'][split]['off_commands_checked']=sum(read(p)['off_policy_steps_checked'] for p in (folder/'cases').glob('*/result.json'))
(run/'result.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
