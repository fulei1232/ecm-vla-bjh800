"""Score all fixed holdout cases without tuning thresholds or selecting checkpoints."""
import json
from collections import Counter
from common import *
import numpy as np

spec=json.loads((RUN/'protocol.json').read_text())
thresholds=spec['offline']['thresholds']
summary={}

def rate(hits,total): return hits/total if total else None
def natural_metrics(rows):
    confusion=Counter(r['label']+'->'+r['signal'] for r in rows)
    counts=Counter(r['label'] for r in rows)
    return dict(n=len(rows),counts=dict(counts),confusion=dict(confusion),
        stop_recall=rate(confusion['stop->stop'],counts['stop']),
        continue_recall=rate(confusion['continue->continue'],counts['continue']),
        uncertain_rate=rate(sum(r['signal'] not in ('continue','stop') for r in rows),len(rows)))

for arm in ['baseline','mixed_N','single_N10']:
    meta=json.loads((RUN/f'{arm}_predictions.json').read_text())
    executed={}
    files=sorted(RUN.glob(f'{arm}_execution_[0-9]*.jsonl'))
    assert files,(arm,'no execution files')
    for path in files:
        assert json.loads(path.with_name(path.stem+'_complete.json').read_text())['complete']
        for line in path.read_text().splitlines():
            row=json.loads(line);idx=row['request_id'];assert idx not in executed
            executed[idx]=row
    expected={r['request_id'] for r in meta['requests'] if r['active']}
    assert set(executed)==expected,(arm,len(executed),len(expected))
    natural=[]
    by_kind={}
    for req in meta['requests']:
        if not req['active']:continue
        result=executed[req['request_id']]
        for kind in req['kinds']:by_kind[(req['id'],kind)]=result
        if 'natural' in req['kinds']:natural.append({**req,'signal':result['signal']})
    arm_result={'natural':natural_metrics(natural),
        'by_N':{str(n):natural_metrics([r for r in natural if r['N']==n]) for n in sorted({r['N'] for r in natural})},
        'by_N_k':{f'{n}/{k}':natural_metrics([r for r in natural if r['N']==n and r['k']==k]) for n,k in sorted({(r['N'],r['k']) for r in natural})},
        'by_source':{kind:natural_metrics([r for r in natural if (r['episode']<100)==(kind=='clean')]) for kind in ['clean','DART']},
        'by_layout':{key:natural_metrics([r for r in natural if r['layout_sha256']==key]) for key in sorted({r['layout_sha256'] for r in natural})},
        'actual_windows':len(executed), 'actual_commands':sum(r['executed_count'] for r in executed.values()),
        'shortened_windows':sum(r['executed_count']<16 for r in executed.values()),
        'guard_clipped_steps':sum(s['guard_clipped'] for r in executed.values() for s in r['steps'])}
    if arm!='baseline':
        pairs=[]
        natural_by_event={r['id']:r for r in natural}
        event_ids=sorted({key[0] for key in by_kind if key[1]=='boundary_continue'})
        for event_id in event_ids:
            def signal(kind):return by_kind[(event_id,kind)]['signal']
            a=by_kind[(event_id,'boundary_continue')]
            b=by_kind[(event_id,'boundary_stop')]
            assert a['anchor']==b['anchor'],('counterfactual initial state differs',arm,event_id)
            length=min(4,len(a['steps']),len(b['steps']))
            actual_delta=max([float(np.max(abs(np.asarray(x['actual_command8'])-np.asarray(y['actual_command8'])))) for x,y in zip(a['steps'][:length],b['steps'][:length])] or [0.])
            joint_delta=max([float(np.max(abs(np.asarray(x['feedback']['q'][:7])-np.asarray(y['feedback']['q'][:7])))) for x,y in zip(a['steps'][:length],b['steps'][:length])] or [0.])
            tcp_delta=max([float(np.linalg.norm(np.asarray(x['feedback']['tcp'])-np.asarray(y['feedback']['tcp']))) for x,y in zip(a['steps'][:length],b['steps'][:length])] or [0.])
            item=dict(event_id=event_id,N=by_kind[(event_id,'boundary_continue')]['N'],
                physical_k=natural_by_event[event_id]['k'],
                paired_anchor_exact=True,actual_first4_steps=length,
                actual_command_first4_max=actual_delta,measured_joint_first4_max=joint_delta,measured_tcp_first4_max_m=tcp_delta,
                boundary_continue=signal('boundary_continue'),boundary_stop=signal('boundary_stop'),
                boundary_correct=signal('boundary_continue')=='continue' and signal('boundary_stop')=='stop',
                same_continue_consistent=signal('same_continue_low')==signal('same_continue_high') and signal('same_continue_low') in ('continue','stop'),
                same_continue_correct=signal('same_continue_low')==signal('same_continue_high')=='continue')
            if (event_id,'same_stop_low') in by_kind:
                item['same_stop_correct']=signal('same_stop_low')==signal('same_stop_high')=='stop'
                item['same_stop_consistent']=signal('same_stop_low')==signal('same_stop_high') and signal('same_stop_low') in ('continue','stop')
            if (event_id,'prompt_stop') in by_kind:
                item['prompt_flip_correct']=signal('prompt_stop')=='stop' and signal('prompt_continue')=='continue'
            pairs.append(item)
        pair_metrics={}
        for field in ['boundary_correct','same_continue_correct','same_stop_correct','same_continue_consistent','same_stop_consistent','prompt_flip_correct']:
            values=[p[field] for p in pairs if field in p]
            pair_metrics[field]={'correct':sum(values),'total':len(values),'rate':rate(sum(values),len(values))}
        arm_result['interventions']=pair_metrics
        prompt_consistent=[p for p in pairs if p['physical_k']==2 and 'prompt_flip_correct' in p]
        arm_result['prompt_flip_physical_k2']={'correct':sum(p['prompt_flip_correct'] for p in prompt_consistent),
            'total':len(prompt_consistent),'rate':rate(sum(p['prompt_flip_correct'] for p in prompt_consistent),len(prompt_consistent)),
            'scope':'descriptive subset with physical k=2 matching supplied k=2; full preregistered prompt-intervention set retained'}
        arm_result['boundary_actual_sensitivity']={
            'pairs':len(pairs),'anchor_exact':all(p['paired_anchor_exact'] for p in pairs),
            'actual_command_nonzero':sum(p['actual_command_first4_max']>0 for p in pairs),
            'joint_feedback_nonzero':sum(p['measured_joint_first4_max']>0 for p in pairs),
            'actual_command_first4_max':max(p['actual_command_first4_max'] for p in pairs),
            'measured_joint_first4_max_rad':max(p['measured_joint_first4_max'] for p in pairs),
            'measured_tcp_first4_max_m':max(p['measured_tcp_first4_max_m'] for p in pairs)}
        arm_result['intervention_by_N']={str(n):{f:{'correct':sum(p[f] for p in pairs if p['N']==n and f in p),'total':sum(p['N']==n and f in p for p in pairs)} for f in pair_metrics} for n in sorted({p['N'] for p in pairs})}
        n=arm_result['natural']
        gates=dict(stop_recall=n['stop_recall']>=thresholds['stop_recall_min'],
            continue_recall=n['continue_recall']>=thresholds['continue_recall_min'],
            uncertainty=n['uncertain_rate']<=thresholds['uncertain_rate_max'],
            boundary_flip=pair_metrics['boundary_correct']['rate']>=thresholds['boundary_flip_min'],
            same_continue=pair_metrics['same_continue_correct']['rate']>=thresholds['same_side_stability_min'])
        if pair_metrics['same_stop_correct']['total']:
            gates['same_stop']=pair_metrics['same_stop_correct']['rate']>=thresholds['same_side_stability_min']
        arm_result.update(gates=gates,passed=all(gates.values()),gate_off_exact=meta['checks']['all_holdout_gate_off_exact'],
            N10_stop_side='unavailable beyond supported k<=10; excluded with explicit coverage count')
        write_json(RUN/f'{arm}_intervention_pairs.json',pairs)
    summary[arm]=arm_result

write_json(RUN/'offline_results.json',summary)
gate={'mixed_N_passed':summary['mixed_N']['passed'],'single_N10_passed':summary['single_N10']['passed'],
      'checkpoint_selection':'fixed step400; no retuning','thresholds':thresholds}
write_json(RUN/'offline_gate.json',gate)
if not gate['mixed_N_passed'] and not gate['single_N10_passed']:
    write_json(RUN/'closed_not_run.json',dict(reason='Neither L1 arm passed the preregistered offline gates; stop for diagnosis before paired closed-loop or capacity escalation.',L2_L3_started=False))
print(json.dumps({arm:{k:v for k,v in result.items() if k in ['natural','interventions','gates','passed']} for arm,result in summary.items()},ensure_ascii=False,indent=2))
