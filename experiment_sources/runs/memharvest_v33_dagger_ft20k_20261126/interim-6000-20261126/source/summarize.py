"""Compare this interim checkpoint to the original 20k all-VLA baseline."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126')
SCOPE = ROOT / 'interim-6000-20261126'
sys.path.insert(0, str(ROOT / 'evaluation/source'))
from finalize import summarize, BASELINE


def main():
    assert (SCOPE / 'plan.json').read_bytes() == (BASELINE / 'plan.json').read_bytes()
    plan = json.loads((SCOPE / 'plan.json').read_text())
    assert len(plan) == 18
    before = [json.loads((BASELINE / '20000' / c['id'] / 'result.json').read_text()) for c in plan]
    after = [json.loads((SCOPE / '6000' / c['id'] / 'result.json').read_text()) for c in plan]
    assert all(r['checkpoint'] == 6000 and r['policy_calls_are_S_or_R'] and
               r['policy']['checkpoint'] == str(SCOPE / 'checkpoint/6000') for r in after)
    pairs = []
    for old, new in zip(before, after, strict=True):
        assert all(old[k] == new[k] for k in ('id', 'scene', 'seed', 'center_m', 'instruction'))
        oi, ni = old['dispatch_inputs'], new['dispatch_inputs']
        pairs.append(dict(case=new['id'], baseline_success=old['strict_success'], finetuned_success=new['strict_success'],
            initial_target_match_unchanged=old['initial_target_matched'] == new['initial_target_matched'],
            initial_isolated_input_identical=oi[0]['isolated_sha256'] == ni[0]['isolated_sha256'] if oi and ni else None,
            initial_wrist_input_identical=oi[0]['wrist_sha256'] == ni[0]['wrist_sha256'] if oi and ni else None))
    old, new = summarize(before), summarize(after)
    assert old['strict_success'] == 0 and old['n'] == new['n'] == 18
    reasons = Counter()
    for r in after:
        if r['strict_success']: reason = 'success'
        elif not r['initial_target_matched']: reason = 'initial_target_missing'
        elif not r['selection_correct']: reason = 'selection_error'
        elif r['collateral_detachment']: reason = 'non_target_detached'
        elif not r['target_detached']: reason = 'target_not_detached'
        elif not r['target_in_basket']: reason = 'target_not_in_basket'
        elif r['still_held']: reason = 'target_still_held'
        elif not r['returned_open']: reason = 'not_returned_open'
        elif r['traces'] and r['traces'][-1]['timed_out']: reason = 'final_attempt_timeout'
        elif not r['report']['success']: reason = 'harness_verification_failed'
        else: reason = 'other_strict_criterion'
        r['primary_outcome'] = reason
        reasons[reason] += 1
    report = dict(status='COMPLETED', finetune_step=6000, baseline=old, finetuned=new,
        improvement_percentage_points=100 * (new['success_rate'] - old['success_rate']),
        improved_cases=[p['case'] for p in pairs if p['finetuned_success'] and not p['baseline_success']],
        paired_input_validation=pairs, outcome_counts=dict(reasons), cases=after,
        checkpoint_snapshot=json.loads((SCOPE / 'checkpoint-snapshot.json').read_text()),
        protocol=json.loads((SCOPE / 'protocol.json').read_text()),
        training_progress_at_test_end=json.loads((ROOT / 'train/progress.json').read_text()),
        heldout_min_training_distance_mm=json.loads((ROOT / 'prepared/validated.json').read_text())['heldout_min_distance_mm'],
        limitations=['Interim 6k checkpoint; training continues to its precommitted 20k target',
                     '18 held-out positions, one seed per case; 50/100 mm offsets only',
                     'Existing at-most-two-attempt harness and real VLM/SAM; perception failures stay in denominator',
                     'All robot control is S/R VLA; simulator truth is used only by the referee'])
    (SCOPE / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases','protocol','paired_input_validation')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
