"""Compare the fixed final DAgger checkpoint against the frozen 20k baseline."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_dagger_ft20k_20261126')
BASELINE = ROOT.parent / 'memharvest_v33_pi05_20261124/harness-generalization-20261126'


def summarize(rows):
    keys = ('strict_success', 'physical_success', 'first_attempt_success', 'target_detached',
            'target_in_basket', 'returned_open', 'wrong_pick', 'collateral_detachment',
            'initial_target_matched', 'selection_correct')
    result = dict(n=len(rows), **{k: sum(bool(r[k]) for r in rows) for k in keys})
    result['success_rate'] = result['strict_success'] / len(rows)
    matched = [r for r in rows if r['initial_target_matched']]
    result['perception_conditioned'] = dict(n=len(matched), success=sum(r['strict_success'] for r in matched),
                                          success_rate=sum(r['strict_success'] for r in matched) / len(matched) if matched else None)
    result['false_success_reports'] = sum(r['report']['success'] and not r['physical_success'] for r in rows)
    result['attempts'] = sum(r['report']['attempts'] for r in rows)
    result['saved_by_retry'] = sum(r['strict_success'] and not r['first_attempt_success'] for r in rows)
    result['by_shift_mm'] = {str(s): {'n': sum(r['shift_mm'] == s for r in rows),
                                   'success': sum(r['strict_success'] for r in rows if r['shift_mm'] == s)} for s in (50, 100)}
    return result


def main():
    scope = ROOT / 'evaluation'
    plan = json.loads((scope / 'plan.json').read_text())
    assert len(plan) == 18 and (scope / 'plan.json').read_bytes() == (BASELINE / 'plan.json').read_bytes()
    baseline = [json.loads((BASELINE / '20000' / c['id'] / 'result.json').read_text()) for c in plan]
    trained = [json.loads((scope / '20000' / c['id'] / 'result.json').read_text()) for c in plan]
    expected = str(ROOT / 'train/checkpoints/20000')
    assert all(r['policy']['checkpoint'] == expected and r['policy_calls_are_S_or_R'] for r in trained)
    hashes = json.loads((scope / 'evaluation-source-sha256.json').read_text())
    for name, digest in hashes.items():
        assert hashlib.sha256((scope / 'source' / name).read_bytes()).hexdigest() == digest, name
    assert (ROOT / 'train/assets/norm_stats.json').read_bytes() == (BASELINE.parent / 'formal-h800/assets/norm_stats.json').read_bytes()
    pairs = []
    for old, new in zip(baseline, trained, strict=True):
        assert all(old[k] == new[k] for k in ('id', 'scene', 'seed', 'center_m', 'instruction'))
        oi, ni = old['dispatch_inputs'], new['dispatch_inputs']
        pairs.append(dict(case=new['id'], baseline_success=old['strict_success'], finetuned_success=new['strict_success'],
                          initial_target_match_unchanged=old['initial_target_matched'] == new['initial_target_matched'],
                          initial_isolated_input_identical=oi[0]['isolated_sha256'] == ni[0]['isolated_sha256'] if oi and ni else None,
                          initial_wrist_input_identical=oi[0]['wrist_sha256'] == ni[0]['wrist_sha256'] if oi and ni else None))
    before, after = summarize(baseline), summarize(trained)
    mixture = json.loads((ROOT / 'prepared/validated.json').read_text())
    report = dict(status='COMPLETED', baseline=before, finetuned=after,
                  improvement_percentage_points=100 * (after['success_rate'] - before['success_rate']),
                  improved_cases=[r['case'] for r in pairs if r['finetuned_success'] and not r['baseline_success']],
                  regressed_cases=[r['case'] for r in pairs if r['baseline_success'] and not r['finetuned_success']],
                  paired_input_validation=pairs, cases=trained,
                  training_config=json.loads((ROOT / 'train/config.json').read_text()),
                  evaluation_protocol=json.loads((scope / 'protocol.json').read_text()),
                  heldout_min_distance_mm=mixture['heldout_min_distance_mm'],
                  limitations=['18 fixed held-out positions, one seed each; not a broad field success-rate estimate',
                               'Existing at-most-two-attempt harness; report includes perception failures',
                               'Fixed final checkpoint, not selected by held-out performance',
                               'All S/R robot control is VLA; no teacher takeover or forced grasp attachment'])
    (ROOT / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    text = (f"20k 基线：{before['strict_success']}/{before['n']}（{before['success_rate']:.1%}）。\n"
            f"DAgger 微调：{after['strict_success']}/{after['n']}（{after['success_rate']:.1%}）。\n"
            f"完整 harness 成功率变化：{report['improvement_percentage_points']:+.2f} 个百分点。\n"
            f"初始目标识别成功的子集：基线 {before['perception_conditioned']['success']}/{before['perception_conditioned']['n']}，"
            f"微调后 {after['perception_conditioned']['success']}/{after['perception_conditioned']['n']}。\n"
            f"摘下目标果 {after['target_detached']}/18，目标入篮 {after['target_in_basket']}/18，"
            f"错误采摘 {after['wrong_pick']}，附带脱果 {after['collateral_detachment']}。\n"
            "成功要求：摘对果、释放入篮、张爪回位、无误摘/附带脱果、最终执行未超时，并由 harness 正确结算。\n"
            "全程 VLA 控制；这里只覆盖 18 个保留果位，每个一个种子，不能代表真实农田成功率。\n")
    (ROOT / 'comparison.md').write_text(text)
    print(text, flush=True)


if __name__ == '__main__':
    main()
