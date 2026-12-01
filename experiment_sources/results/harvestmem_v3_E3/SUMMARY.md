# HarvestMem v3 E3 Summary

Updated 2026-11-12 15:30:40

| Arm | Task | Done | Success | Rate | Mean steps | Return follow | Target follow |
|---|---|---:|---:|---:|---:|---:|---:|
| A | count | 40 | 0 | 0.0% | 1110.3 | 12.5% | 0.0% |
| A | occluded_ripe | 40 | 2 | 5.0% | 453.8 | 0.0% | 0.0% |
| D | count | 40 | 0 | 0.0% | 917.6 | 22.5% | n/a |
| D | occluded_ripe | 40 | 0 | 0.0% | 556.8 | 0.0% | n/a |
| E | count | 40 | 0 | 0.0% | 995.4 | 25.0% | n/a |
| E | occluded_ripe | 40 | 3 | 7.5% | 432.2 | 0.0% | n/a |

## Count by N

| Arm | N2-4 | N5-7 | N8-10 |
|---|---:|---:|---:|
| A | 0/10 | 0/16 | 0/14 |
| D | 0/10 | 0/16 | 0/14 |
| E | 0/10 | 0/16 | 0/14 |

## Failure categories

| Arm | Task | Category | Count |
|---|---|---|---:|
| A | count | budget | 8 |
| A | count | count_reached_without_completion | 11 |
| A | count | dropped_outside_basket | 24 |
| A | count | finish_signal | 8 |
| A | count | never_pulled_fruit | 14 |
| A | count | overpick | 11 |
| A | count | robot_drop | 13 |
| A | count | tcp_stuck_300 | 24 |
| A | occluded_ripe | dropped_outside_basket | 16 |
| A | occluded_ripe | occluded_green_picked | 26 |
| A | occluded_ripe | tcp_stuck_300 | 5 |
| A | occluded_ripe | timeout | 4 |
| D | count | budget | 6 |
| D | count | count_reached_without_completion | 13 |
| D | count | dropped_outside_basket | 16 |
| D | count | finish_signal | 18 |
| D | count | never_pulled_fruit | 22 |
| D | count | overpick | 12 |
| D | count | robot_drop | 4 |
| D | count | tcp_stuck_300 | 19 |
| D | occluded_ripe | dropped_outside_basket | 11 |
| D | occluded_ripe | never_pulled_fruit | 3 |
| D | occluded_ripe | occluded_green_picked | 28 |
| D | occluded_ripe | tcp_stuck_300 | 6 |
| D | occluded_ripe | timeout | 7 |
| E | count | budget | 5 |
| E | count | count_reached_without_completion | 15 |
| E | count | dropped_outside_basket | 30 |
| E | count | finish_signal | 5 |
| E | count | never_pulled_fruit | 8 |
| E | count | overpick | 14 |
| E | count | robot_drop | 16 |
| E | count | tcp_stuck_300 | 23 |
| E | occluded_ripe | dropped_outside_basket | 7 |
| E | occluded_ripe | never_pulled_fruit | 1 |
| E | occluded_ripe | occluded_green_picked | 28 |
| E | occluded_ripe | tcp_stuck_300 | 4 |
| E | occluded_ripe | timeout | 4 |

## Event counts

| Arm | Task | Event | Count |
|---|---|---|---:|
| A | count | basket_confirmed | 119 |
| A | count | pick_place_displacement_fallback | 47 |
| A | count | pick_place_timeout_fallback | 37 |
| A | count | robot_detached | 132 |
| A | count | target_selected | 158 |
| A | count | wrong_fruit_detached | 11 |
| A | occluded_ripe | basket_confirmed | 42 |
| A | occluded_ripe | pick_place_displacement_fallback | 9 |
| A | occluded_ripe | pick_place_timeout_fallback | 1 |
| A | occluded_ripe | robot_detached | 58 |
| A | occluded_ripe | target_selected | 62 |
| A | occluded_ripe | wrong_fruit_detached | 43 |
| D | count | basket_confirmed | 113 |
| D | count | pick_place_displacement_fallback | 44 |
| D | count | pick_place_timeout_fallback | 29 |
| D | count | robot_detached | 117 |
| D | count | target_selected | 147 |
| D | count | wrong_fruit_detached | 2 |
| D | occluded_ripe | basket_confirmed | 32 |
| D | occluded_ripe | pick_place_displacement_fallback | 4 |
| D | occluded_ripe | robot_detached | 43 |
| D | occluded_ripe | target_selected | 50 |
| D | occluded_ripe | wrong_fruit_detached | 39 |
| E | count | basket_confirmed | 140 |
| E | count | pick_place_displacement_fallback | 45 |
| E | count | pick_place_timeout_fallback | 49 |
| E | count | place_timeout_fallback | 1 |
| E | count | robot_detached | 156 |
| E | count | target_selected | 171 |
| E | count | wrong_fruit_detached | 7 |
| E | occluded_ripe | basket_confirmed | 49 |
| E | occluded_ripe | pick_place_displacement_fallback | 7 |
| E | occluded_ripe | pick_place_timeout_fallback | 7 |
| E | occluded_ripe | robot_detached | 56 |
| E | occluded_ripe | target_selected | 60 |
| E | occluded_ripe | wrong_fruit_detached | 35 |
