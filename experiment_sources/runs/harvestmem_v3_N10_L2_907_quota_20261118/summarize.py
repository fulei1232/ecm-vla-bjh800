from pathlib import Path
import json,hashlib
run=Path(__file__).resolve().parent
prev=run.parent/'harvestmem_v3_N10_L2_edge_train_20261118'
read=lambda p:json.loads(p.read_text())
protocol=read(run/'protocol.json');rest=protocol['rest']
assert read(run/'status.json')['phase']=='complete'
qualified=read(run/'train_pass.json')['qualified']
data=dict(sampling_audit=read(run/'sampling_audit.json'),batch_audit=read(run/'batch_audit.json'),protocol=protocol,qualified=qualified,training={},evals={},teachers=[],bank=read(run/'samples/audit.json'))
def evaluation(folder):
    summary=read(folder/'summary.json');receipt=read(folder/'server_integrity.json')
    assert receipt['base_before']==receipt['base_after'] and receipt['adapter_memory_unchanged']
    assert summary['adapter_sha256']==receipt['adapter_sha256']
    cases=[]
    for pair in summary['pairs']:
        a,b=pair['k9'],pair['k10']
        assert a['anchor']==b['anchor'] and pair['strict_success']==(a['strict_success'] and b['strict_success'])
        assert a['error'] is None and b['error'] is None
        if a['physical_k']==9 and a['end']=='next_pick_delivered':
            assert a['end']=='next_pick_delivered' and len(a['new_detached'])==1 and max(a['delivery_streak'].values())>=2
        if b['strict_success']:assert b['max_finish_streak']==40 and b['end']=='native_finish_signal'
        c=dict(event=b['event_id'],seed=b['noise_seed'],pair=pair['strict_success'],physical=a['physical_k'],continue_signal=a['first_signal'],continue_success=a['strict_success'],continue_end=a['end'],stop_signal=b['first_signal'],stop_success=b['strict_success'],hold=b['max_finish_streak'],stop_end=b['end'],steps=b['steps'])
        if b['event_id'] in (907,917,918,1239):
            trace=folder/'cases'/f"pair_{pair['pair_id']:03d}_k10"/'steps.jsonl'
            rows=[json.loads(l) for l in trace.open()];i=max(range(len(rows)),key=lambda j:rows[j]['finish_streak'])
            assert len(rows)==b['steps'] and rows[i]['finish_streak']==b['max_finish_streak']
            err=[[q-r for q,r in zip(x['q'][:7],rest)] for x in rows]
            c.update(pose=sum(max(map(abs,e))<=.05 for e in err),speed=sum(max(map(abs,x['qvel'][:7]))<=.05 for x in rows),hold_end=i+1,initial_hold=b['anchor']['finish_streak'])
            if b['max_finish_streak']>0 and i+1<len(rows):
                c['break']=dict(step=i+2,error=err[i+1],velocity=rows[i+1]['qvel'][:7])
        cases.append(c)
    assert summary['passed']==all(x['pair'] for x in cases)
    for r in summary['per_seed']:
        r['actual_next_pick']=sum(c['continue_end']=='next_pick_delivered' for c in cases if c['seed']==r['seed'] and c['physical']==9)
    return dict(per_seed=summary['per_seed'],cases=cases,passed=summary['passed'],routes=receipt['routes'])
data['evals']['initial']={'train':evaluation(prev/'evals/edge_400_train_gate')}
for arm in protocol['arms']:
    d=read(run/'results'/f'{arm}_400_training.json')
    data['training'][arm]={k:d[k] for k in ('initial_sha256','checkpoint_sha256','base_before','base_after','k0_hash','updates','samples_sha256','exposures','records','order_sha256','gate_off_exact','zero_init_exact','gate_off_command_rows','projection_updates')}
    data['training'][arm]['first_loss']=d['log'][0]['loss']
    fit=read(run/'results'/f'{arm}_400_teacher_fit.json')
    data['training'][arm]['fit']={}
    for label,predicate in [
        ('initial907',lambda r:r['event']==907 and r['offset']==0),
        ('full907',lambda r:r['event']==907 and not r.get('source')),
        ('old_recovery907',lambda r:r['event']==907 and r.get('source')=='actual_deviation'),
        ('old_hold907',lambda r:r['event']==907 and r.get('source')=='edge_hold'),
        ('old_gentle907',lambda r:r['event']==907 and r.get('source')=='edge_gentle'),
        ('new_hold907',lambda r:r.get('source')=='current_hold'),
        ('new_gentle907',lambda r:r.get('source')=='current_gentle')]:
        rows=[r for r in fit['rows'] if r['k']==10 and predicate(r)]
        data['training'][arm]['fit'][label]=sum(r['mean_joint_error'] for r in rows)/len(rows)
    data['evals'][arm]={'train':evaluation(run/'evals'/f'{arm}_400_train_gate')}
    hold=run/'evals'/f'{arm}_400_holdout_gate'
    assert hold.exists()==(arm in qualified)==data['evals'][arm]['train']['passed']
    if hold.exists():data['evals'][arm]['holdout']=evaluation(hold)
for f in sorted((run/'teachers').glob('*.json')):
    d=read(f);assert d['trajectory'][-1]['finish_streak']==40
    if d['start']['finish_streak']>0:assert all(x['finish_streak']==i+1+d['start']['finish_streak'] for i,x in enumerate(d['trajectory']))
    data['teachers'].append({k:d[k] for k in ('event','seed','offset','kind','steps','native_hold')}|dict(initial_hold=d['start']['finish_streak']))
assert len(data['teachers'])==sum(len(c['modes']) for c in protocol['cases'])==9
for k in ('initial_sha256','samples_sha256','updates','base_after'):
    assert data['training']['rebalanced'][k]==data['training']['control'][k],k
(run/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
