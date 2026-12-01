"""Paired harness & policy comparison supporting arbitrary checkpoint steps and 0/50/100 mm shifts."""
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
            success=sum(r['strict_success'] and r['shift_mm']==s for r in rows))
            for s in (0, 50, 100) if any(r['shift_mm']==s for r in rows)})


def main(scope):
    step_dirs = [p for p in scope.iterdir() if p.is_dir() and p.name.isdigit()]
    assert len(step_dirs) == 1, step_dirs
    step_dir = step_dirs[0]
    step = int(step_dir.name)
    rows = [json.loads(p.read_text()) for p in sorted(step_dir.glob('*/result.json'))]
    pure_modes = {r.get('pure_vla', False) for r in rows}
    if len(pure_modes) > 1:
        raise ValueError('Cannot mix pure VLA and Harness results')
    noise_levels = {r.get('depth_noise_mm', 0.0) for r in rows}
    if len(noise_levels) > 1:
        raise ValueError('Cannot compare results with mixed depth_noise_mm')
    depth_noise_mm = next(iter(noise_levels), 0.0)
    base_dir = ROOT / ('interim-6000-20261126/6000' if step == 6000 else 'evaluation/20000')
    baseline = []
    paired = []
    for new in rows:
        assert new['policy_calls_are_S_or_R']
        assert new['report']['attempts'] <= 2
        assert sum(t['steps'] for t in new['traces']) <= 1200
        old_path = base_dir / new['id'] / 'result.json'
        if old_path.is_file():
            old = json.loads(old_path.read_text())
            baseline.append(old)
            same = (not old['dispatch_inputs'] and not new['dispatch_inputs'] or
                    bool(old['dispatch_inputs'] and new['dispatch_inputs']) and
                    old['dispatch_inputs'][0] == new['dispatch_inputs'][0])
            baseline_noise_mm = old.get('depth_noise_mm', 0.0)
            iso_mode = (new.get('recovery_config') or {}).get('isolation_mode', 'depth_aware')
            if baseline_noise_mm == depth_noise_mm and iso_mode == 'depth_aware':
                assert same, new['id']
            paired.append(dict(id=new['id'], baseline_success=old['strict_success'],
                candidate_success=new['strict_success'], initial_inputs_identical=same,
                baseline_depth_noise_mm=baseline_noise_mm, depth_noise_mm=depth_noise_mm,
                simulation_s=new.get('simulation_s'), policy_calls=new.get('policy_calls')))
    report = dict(status='COMPLETED', pure_vla=next(iter(pure_modes), False), checkpoint=step, depth_noise_mm=depth_noise_mm,
                  baseline=summarize(baseline) if baseline else None,
                  candidate=summarize(rows), paired=paired, cases=rows,
                  source_sha256=json.loads((scope/'source-sha256.json').read_text()))
    (scope/'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases','source_sha256')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
