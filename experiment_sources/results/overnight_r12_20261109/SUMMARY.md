# Overnight R12 diagnosis (dev 200–239, exploratory)

Updated 2026-11-10 13:55. Arms: K0 uniform | KA event memory | OR uniform + told the basket count (ceiling, diagnostic only) | NM no memory.

| arm | task | done | success | rate | fail reasons |
|---|---|---|---|---|---|
| K0 | count | 40 | 0 | 0% | early_start:32, overpick:4, robot_drop:3, finish_signal:1 |
| K0 | occluded_ripe | 40 | 1 | 2% | fail:35, timeout:4 |
| KA | count | 40 | 0 | 0% | early_start:28, robot_drop:5, overpick:4, budget:2, finish_signal:1 |
| KA | occluded_ripe | 40 | 1 | 2% | fail:36, timeout:3 |
| OR | count | 40 | 0 | 0% | early_start:29, robot_drop:5, overpick:5, budget:1 |
| OR | occluded_ripe | 40 | 2 | 5% | fail:35, timeout:3 |
| NM | count | 40 | 0 | 0% | early_start:30, budget:4, overpick:3, finish_signal:2, robot_drop:1 |
| NM | occluded_ripe | 40 | 1 | 2% | fail:35, timeout:4 |

## Count by N (success/episodes); memory_fail = overpick or stopped short

| arm | N2-4 | N5-7 | N8-10 | memory_fail |
|---|---|---|---|---|
| K0 | 0/10 | 0/16 | 0/14 | 5/40 |
| KA | 0/10 | 0/16 | 0/14 | 5/40 |
| OR | 0/10 | 0/16 | 0/14 | 5/40 |
| NM | 0/10 | 0/16 | 0/14 | 5/40 |

Errors (engineering) are excluded and retried once on resume. Logs: runs/overnight_r12_20261109/logs, per-episode: results/overnight_r12_20261109/<arm>/<task>/ep*/
