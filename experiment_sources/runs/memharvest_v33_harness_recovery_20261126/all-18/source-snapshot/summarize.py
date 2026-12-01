"""Paired harness comparison at identical pinned 6k weights and 18 fixed cases."""
import json
from pathlib import Path
import sys

ROOT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126')


def summarize(rows):
    return dict(n=len(rows), strict_success=sum(r['strict_success'] for r in rows),
        first_attempt_success=sum(r['first_attempt_success'] for r in rows),
        saved_by_retry=sum(r['strict_success'] and not r['first_attempt_success'] for r in rows),
        target_detached=sum(r['target_detached'] for r in rows),
        target_in_basket=sum(r['target_in_basket'] for r in rows),
        wrong_pick=sum(r['wrong_pick'] for r in rows),
        collateral_detachment=sum(r['collateral_detachment'] for r in rows),
        returned_open=sum(r['returned_open'] for r in rows),
        false_success_reports=sum(r['report']['success'] and not r['strict_success'] for r in rows),
        attempts=sum(r['report']['attempts'] for r in rows),
        S_steps=sum(t['steps'] for r in rows for t in r['traces']),
        R_steps=sum(t['home_steps'] for r in rows for t in r['traces']),
        vlm_diagnoses=sum(c['kind']=='diagnose_failure' for r in rows for c in r['vlm_calls']),
        refreshes=sum(x['kind']=='refresh' for r in rows for x in r.get('recovery_log', [])),
        detach_confirmations=sum(e['type']=='DETACH_CONFIRMED' for r in rows for t in r['traces'] for e in t['events']),
        stagnation_events=sum(e['type']=='PROGRESS_STALLED' for r in rows for t in r['traces'] for e in t['events']),
        by_shift={str(s):dict(n=sum(r['shift_mm']==s for r in rows),
            success=sum(r['strict_success'] and r['shift_mm']==s for r in rows)) for s in (50,100)})


def main(scope):
    rows = [json.loads(p.read_text()) for p in sorted((scope/'6000').glob('*/result.json'))]
    baseline = [json.loads((ROOT/'interim-6000-20261126/6000'/r['id']/'result.json').read_text()) for r in rows]
    paired = []
    for old, new in zip(baseline, rows, strict=True):
        assert new['policy_calls_are_S_or_R']
        assert new['report']['attempts'] <= 2
        assert sum(t['steps'] for t in new['traces']) <= 1200
        assert new['policy']['checkpoint'] == old['policy']['checkpoint']
        same = (not old['dispatch_inputs'] and not new['dispatch_inputs'] or
                bool(old['dispatch_inputs'] and new['dispatch_inputs']) and
                old['dispatch_inputs'][0] == new['dispatch_inputs'][0])
        assert same, new['id']
        paired.append(dict(id=new['id'], baseline_success=old['strict_success'],
            candidate_success=new['strict_success'], initial_inputs_identical=same,
            simulation_s=new.get('simulation_s'), policy_calls=new.get('policy_calls')))
    report = dict(status='COMPLETED', checkpoint=6000, baseline=summarize(baseline),
                  candidate=summarize(rows), paired=paired, cases=rows,
                  source_sha256=json.loads((scope/'source-sha256.json').read_text()))
    (scope/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases','source_sha256')},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
