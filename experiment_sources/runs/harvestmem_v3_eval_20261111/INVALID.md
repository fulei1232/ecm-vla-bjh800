# INVALID: HarvestMem v3 evaluation

This directory is retained for provenance, but its results are void and must
not be used as HarvestMem fruit-picking results.

## Why it is invalid

- The runner evaluated RoboMME `VideoUnmask` and `VideoPlaceOrder`, not
  `FruitPickTaskV2-v0` with `rm75b_eg2`.
- The task prompt was a RoboMME container/cube instruction, for example
  `watch the video carefully, then pick up the container hiding the green cube`.
- The evaluation used the RoboMME `val` split and seed `1060000`, not the
  HarvestMem dev seeds `4200000 + 16 * episode`.
- The rollout budget was 1300 steps. HarvestMem Count uses 2800 steps and
  Occluded uses 1300 steps.
- The recorded environment was the RoboMME Panda/table/cube scene, not the
  fruit-tree, basket, and RM75 scene.
- The SG prompt contained no HarvestMem grounded subgoal.

The original files, logs, and summaries remain unchanged. They are kept only
as an audit trail of the wrong-environment run.

Evidence: `sg/VideoUnmask/val_00/result.json`, `sg/summary.json`,
`k0/summary.json`.
