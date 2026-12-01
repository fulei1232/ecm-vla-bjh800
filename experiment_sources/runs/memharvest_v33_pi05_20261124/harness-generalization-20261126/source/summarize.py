from pathlib import Path
import json
import sys

root=Path(sys.argv[1])
previous=json.loads((root.parent/'generalization20k-20261126/dynamic/final-audit.json').read_text())
previous_rows=[r for r in previous['cases'] if r['shift_mm']]
result={'expected_per_checkpoint':18,'previous_direct_20k':{
    'n':len(previous_rows),'success':sum(r['strict_success'] for r in previous_rows),
    'target_detached':sum(r['target_detached'] for r in previous_rows),
    'wrong_pick':sum(r['wrong_pick'] for r in previous_rows),
    'collateral_detachment':sum(r['collateral_detachment'] for r in previous_rows)}}
for checkpoint in (20000,10000):
    rows=[json.loads(p.read_text()) for p in sorted((root/str(checkpoint)).glob('Apple_*/result.json'))]
    assert len({r['id'] for r in rows})==len(rows)
    assert all(r['checkpoint']==checkpoint and r['policy_calls_are_S_or_R'] for r in rows)
    result[str(checkpoint)]={
        'completed':len(rows),
        **{key:sum(bool(r[key]) for r in rows) for key in
           ('initial_target_matched','selection_correct','first_attempt_success','physical_success','strict_success',
            'wrong_pick','collateral_detachment','target_detached','target_in_basket')},
        'reported_success':sum(r['report']['success'] for r in rows),
        'false_success_reports':sum(r['report']['success'] and not r['physical_success'] for r in rows),
        'retried_cases':sum(r['report']['retries']>0 for r in rows),
        'saved_by_retry':sum(r['strict_success'] and not r['first_attempt_success'] and r['report']['retries']>0 for r in rows),
        'attempts':sum(r['report']['attempts'] for r in rows),
        'close_vetoes':sum(r['close_vetoes'] for r in rows),
        'arbitrations':sum(r['arbitrations'] for r in rows),
        'rejected_cases':sum(r['report']['state']=='rejected' for r in rows),
        'blocked_cases':sum(r['report']['state']=='blocked' for r in rows),
        'real_vlm_calls':sum(sum(c['kind'] in ('compile','arbitrate','inspect_defects') for c in r['vlm_calls']) for r in rows),
        'cases':rows}
    result[str(checkpoint)]['by_shift']={str(shift):{
        'n':sum(r['shift_mm']==shift for r in rows),
        'success':sum(r['strict_success'] for r in rows if r['shift_mm']==shift),
        'target_detached':sum(r['target_detached'] for r in rows if r['shift_mm']==shift)} for shift in (50,100)}
(root/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:({a:b for a,b in v.items() if a!='cases'} if isinstance(v,dict) else v)
                  for k,v in result.items()},ensure_ascii=False,indent=2))
