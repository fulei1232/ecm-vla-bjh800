"""Score final paired probes without calling accidental basket arrival a good placement."""

import json
from pathlib import Path

out = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_pi05_20261124/gripper-vla-20261125')
summary = {}
for design in ('stock', 'cradle'):
    folder = out / ('release-' + design)
    if not (folder / 'trials.jsonl').exists():
        continue
    rows = []
    for row in map(json.loads, (folder / 'trials.jsonl').read_text().splitlines()):
        frames = json.loads((folder / f"trace-{row['seed']}.json").read_text())
        target = row['target']
        losses = []
        for previous, current in zip(frames, frames[1:]):
            a, b = previous['fruit'][target], current['fruit'][target]
            if not b['attached'] and max(a['pads']) >= .15 and max(b['pads']) < .12:
                losses.append(dict(time_s=current['t'], skill=current['skill'], jaw_command_m=current['jaw_cmd'],
                                   clearance_before_loss_mm=a['floor_clearance_mm'],
                                   floor_clearance_mm=b['floor_clearance_mm'], xyz=b['xyz']))
        last = frames[-1]
        held = max(last['fruit'][target]['pads']) >= .15 and not last['fruit'][target]['attached']
        jaw_open = min(last['jaw_pos']) >= .034
        blocked = 'PLACEMENT_BLOCKED' in row['event_types']
        returned = row['truth']['rest_error_rad'] < .05 and jaw_open
        strict = (row['target_in_basket'] and row['released_in_basket'] and returned
                  and not row['wrong_pick'] and not row['collateral_drop'] and not row['timed_out'] and not blocked)
        rows.append(dict(scene=row['scene_id'], target=target, seed=row['seed'],
                         target_in_basket=row['target_in_basket'], supported_release=row['released_in_basket'],
                         returned=returned, timed_out=row['timed_out'], blocked=blocked, still_held=held,
                         target_lost_outside=target in row['truth']['dropped_or_lost'] and not held,
                         wrong_pick=row['wrong_pick'], strict_success=strict, first_contact_loss=losses[0] if losses else None,
                         final_arm_error_rad=row['truth']['rest_error_rad'], final_jaw_positions_m=last['jaw_pos']))
    counts = {key: sum(row[key] for row in rows) for key in
              ('target_in_basket','supported_release','returned','timed_out','blocked','still_held',
               'target_lost_outside','wrong_pick','strict_success')}
    summary[design] = dict(trials=len(rows), counts=counts, cases=rows)
(out / 'release-comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps({key: {'trials': val['trials'], **val['counts']} for key, val in summary.items()}, indent=2))
