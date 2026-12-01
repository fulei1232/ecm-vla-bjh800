"""Check completion, identical paired inputs, journal replay, and frozen runtime."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from harness.memory import Memory

root=Path(sys.argv[1])
data=json.loads((root/'comparison.json').read_text())
plan=json.loads((root/'plan.json').read_text())
assert len(plan)==18
for checkpoint in (20000,10000):
    group=data[str(checkpoint)]
    assert group['completed']==18
    assert len({r['id'] for r in group['cases']})==18
    for r in group['cases']:
        assert r['policy']['checkpoint'].endswith('/checkpoints/'+str(checkpoint))
        assert r['policy_calls_are_S_or_R']
        assert r['report']['attempts']<=2
        assert r['strict_success']==bool(r['physical_success'] and r['report']['success'] and r['selection_correct'])
        assert Memory.replay(root/str(checkpoint)/r['id']/'events.jsonl') is not None
    group['veto_cases']=sum(r['close_vetoes']>0 for r in group['cases'])
    group['veto_cases_without_non_target_detachment']=sum(r['close_vetoes']>0 and not r['collateral_detachment'] for r in group['cases'])
    group['correct_delivery_and_rest_even_if_timed_out']=sum(
        r['target_in_basket'] and r['returned_open'] and not r['still_held'] and not r['collateral_detachment']
        and any(t['released_in_basket'] for t in r['traces']) for r in group['cases'])
    group['failure_stage_counts']={
        'no_dispatch':sum(not r['traces'] for r in group['cases']),
        'blocked':sum(r['report']['state']=='blocked' for r in group['cases']),
        'non_target_detached':sum(r['collateral_detachment'] for r in group['cases']),
        'correct_target_never_detached':sum(bool(r['traces']) and not r['target_detached'] for r in group['cases'])}
paired=[]
by_checkpoint={k:{r['id']:r for r in data[str(k)]['cases']} for k in (20000,10000)}
for c in plan:
    a,b=by_checkpoint[20000][c['id']],by_checkpoint[10000][c['id']]
    assert all(a[k]==b[k] for k in ('seed','center_m','instruction','scene','gripper','reference_dynamic_id'))
    assert a['initial_anchors']==b['initial_anchors'],c['id']
    images_equal=None
    if a['traces'] and b['traces']:
        images_equal=all((root/'20000'/c['id']/n).read_bytes()==(root/'10000'/c['id']/n).read_bytes()
                         for n in ('initial-environment.png','initial-isolated.png','initial-wrist.png'))
        assert images_equal,c['id']
    paired.append(dict(case=c['id'],initial_images_identical=images_equal,
                       success_20k=a['strict_success'],success_10k=b['strict_success']))
runtime=root/'source/runtime'
hashes=json.loads((root/'runtime-hashes.json').read_text())
assert all(hashlib.sha256((runtime/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
transition=json.loads((root/'extra10k.json').read_text())
start_10k=datetime.fromisoformat(transition['started']).timestamp()
assert max((root/'20000'/c['id']/'result.json').stat().st_mtime for c in plan)<start_10k
data['protocol']=json.loads((root/'protocol.json').read_text())
data['paired_input_validation']=paired
data['20k_first_attempt_vs_direct']=json.loads((root/'20k-vs-direct-audit.json').read_text())
data['checkpoint_order_verified']=True
data['limitations']=['One deterministic scene/seed per position, with the existing at-most-two-attempt policy.',
    'Numbered Chinese target instructions, not a varied-language or ambiguous-reference benchmark.',
    'Three targets absent from perception remain unavailable references; no substitute targets are invented.',
    'Physical referee truth only scores outcomes; all robot control comes from S/R VLA.']
(root/'final-comparison.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:{a:b for a,b in data[k].items() if a!='cases'} for k in ('20000','10000')},ensure_ascii=False,indent=2))
