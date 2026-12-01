import json
from pathlib import Path
import sys
from collections import defaultdict

out = Path(sys.argv[1])
rows = [json.loads(p.read_text()) for p in sorted(out.glob('Apple_*/result.json'))]
groups = defaultdict(list)
for row in rows:
    groups[row['shift_mm']].append(row)
keys = ['target_detected', 'target_detached', 'target_in_basket', 'released_in_basket',
        'returned_open', 'strict_success', 'timed_out', 'still_held', 'hold_lost',
        'wrong_pick', 'collateral_detachment']
summary = {}
for shift, group in sorted(groups.items()):
    summary[str(shift)] = dict(n=len(group), **{k: sum(bool(r[k]) for r in group) for k in keys})
    summary[str(shift)]['visible_min_px'] = min(r['visible_px'] for r in group)
    summary[str(shift)]['max_erased_fraction'] = max(r['target_erased_fraction'] or 0 for r in group)
result = dict(completed=len(rows), total=27, conditions=summary,
              cases=[{k:r[k] for k in ('id','scene','target_detected','anchor_error_mm','visible_px',
                 'target_erased_fraction','target_detached','target_in_basket','strict_success','timed_out',
                 'still_held','returned_open','hold_lost','released_in_basket','closest_tcp_before_detach_mm',
                 'first_close_new_mm','first_close_old_mm','stem_drift_mm','steps','home_steps')} for r in rows])
(out/'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='cases'}, indent=2, ensure_ascii=False))
