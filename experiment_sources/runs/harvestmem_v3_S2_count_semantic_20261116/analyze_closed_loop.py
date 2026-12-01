"""Read-only analysis of all predeclared trials; no selection or extra rollouts."""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent

def main():
    completed = json.loads((R / 'closed_loop_results.json').read_text())
    guard_path = R.parents[1] / 'results/fruit_k0v2_gate_20261102/guard_v2.json'
    guard = json.loads(guard_path.read_text())
    lower, upper, delta = (np.asarray(guard[k]) for k in ['lower', 'upper', 'v_max'])
    rows = []
    for s in completed['rows']:
        p = R / 'closed_loop' / s['arm'] / s['mode'] / f"seed{s['policy_seed']}"
        trace = [json.loads(x) for x in (p / 'trace.jsonl').read_text().splitlines()]
        by_t = {x['timestep']: x for x in trace}
        commands = [json.loads(x) for x in (p / 'actions.jsonl').read_text().splitlines()]
        filters = [json.loads(x) for x in (p / 'filter_trace.jsonl').read_text().splitlines()]
        issued = [a for x in filters for a in x['executed_actions']]
        clip_joints = np.zeros(7, dtype=int)
        max_clip = 0.
        first_clip = None
        for log, command in zip(commands, issued):
            proposed = np.asarray(command, dtype=np.float32).astype(np.float64)
            measured = np.asarray(by_t[log['step']]['joint_qpos'])
            lo, hi = np.maximum(lower, measured-delta), np.minimum(upper, measured+delta)
            projection = lo > hi
            target = np.clip(proposed[:7], lower, upper)
            applied = np.where(projection, measured+np.clip(target-measured, -delta, delta), np.clip(proposed[:7], lo, hi))
            clipped = applied != proposed[:7]
            assert bool(clipped.any()) == log['guard_clipped']
            assert bool(projection.any()) == log['guard_projection']
            clip_joints += clipped
            change = float(abs(applied-proposed[:7]).max())
            max_clip = max(max_clip, change)
            if clipped.any() and first_clip is None:
                first_clip = {'step': log['step'], 'proposed_arm': proposed[:7].tolist(),
                              'measured_arm': measured.tolist(), 'guarded_arm': applied.tolist(), 'max_change_rad': change}
        count = s['count_diagnostics']
        ready = [x for x in count if x['ready_pose']]
        contradictory = [x for x in ready if x['actual_count'] == x['prediction'] < 2
                         and x['first16_target_rest_error'] <= .05]
        confusion = collections.Counter((x['actual_count'], x['prediction']) for x in count)
        first_grasp = next((x['timestep'] for x in trace if x['grasped']), None)
        row = {k: v for k, v in s.items() if k != 'count_diagnostics'}
        row.update(
            first_grasp_step=first_grasp,
            grasped_frames=sum(x['grasped'] for x in trace),
            first_one_in_basket=next((x['timestep'] for x in trace if x['n_in_basket'] >= 1), None),
            first_two_in_basket=next((x['timestep'] for x in trace if x['n_in_basket'] >= 2), None),
            minimum_distance_to_any_hanging_fruit=min(x['fruit_distance'] for x in trace),
            final_rest_error_rad=trace[-1]['rest_error_rad'],
            final_speed_rad_s=trace[-1]['speed_rad_s'],
            count_query_count=len(count), ready_query_count=len(ready),
            count_confusion=[{'actual': a, 'predicted': b, 'queries': n} for (a, b), n in sorted(confusion.items())],
            first_nonzero_count_readout=next((x for x in count if x['prediction'] > 0), None),
            correct_count_but_rest_targets_at_ready=contradictory,
            last_five_ready_queries=ready[-5:], last_count_query=count[-1] if count else None,
            native_guard_reconstruction={'all_recorded_flags_match': True, 'clipped_frames_by_joint': clip_joints.tolist(),
                                         'maximum_command_change_rad': max_clip, 'first_clipped_command': first_clip},
        )
        rows.append(row)
    result = {
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'interpretation': [
            'Count head is a diagnostic readout of shared memory, not an input to the actor or a stop controller.',
            'Correct count with rest-like raw action at count one localizes early stop to policy output, not command filtering.',
            'A ready-query accuracy of 1.0 can mean only the initial query in a failed approach episode; inspect denominators.',
            'actions.jsonl stores pre-guard commands. Native joint guards are unchanged and can modify actual simulator targets; reconstructed from full-precision filter logs and measured joints.',
            'Counts during failed grasps and transport are not reliably calibrated by expert-boundary offline probes.',
            'These post-hoc descriptions do not change predeclared outcomes, checkpoints or acceptance thresholds.',
        ],
        'outcomes': {arm: {mode: dict(collections.Counter((x['outcome'] + '/' + x['reason']) for x in rows
                        if x['arm'] == arm and x['mode'] == mode)) for mode in ['normal', 'density']}
                     for arm in ['frozen', 'control', 'count_aux']},
        'all_filter_and_pre_guard_commands_verified': all(x['filter_max_error'] < 2e-6 and x['command_max_error'] < 2e-6 for x in rows),
        'all_native_guard_flags_reproduced': True,
        'all_native_guards_inactive': all(x['guard_clipped_steps'] == x['guard_projection_steps'] == 0 for x in rows),
        'native_guard': {'path': str(guard_path), 'sha256': hashlib.sha256(guard_path.read_bytes()).hexdigest(), 'settings': guard},
        'rows': rows,
    }
    (R / 'closed_loop_failure_analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ['rows', 'native_guard', 'interpretation']}))

if __name__ == '__main__':
    main()
