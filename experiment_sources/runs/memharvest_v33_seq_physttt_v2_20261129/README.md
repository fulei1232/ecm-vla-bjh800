# A6-v2: SeqPhysTTT-Rel-v2-pi0.5

Isolated run; all caches, temporary files, metrics and checkpoints stay here.
The two A5 Python references are byte-for-byte copies. No historical run is modified.
Initialization follows the A5 trainer: official pi05_base plus zero adapter outputs;
this run does not claim to inherit the measured OOD score of a trained A5 checkpoint.

## Architecture
- Exact A5 80-D relative/Fourier features -> direct 128-D swish encoder.
- Prefix: [h_rel(128), m_seq(64)] -> zero linear -> TWO APPENDED tokens.
- Action AdaRMS: [h_rel(128), m_seq(64), phase(64)] -> zero linear.
- Four normalized-key 64x64 delta-rule writes, always starting from learned W0.
  V stays differentiable for the cross-frame action meta-gradient.
- Learned sigmoid write gate multiplied by online anchor-validity flag; missing
  observations freeze W exactly, including the prior-decay term.
- Four self checks and A5 physical-action masking, gripper/horizon/velocity loss.
- 30% of pick sequences hide the last one or two frames: environment-view cutout,
  anchor channels and target-derived legacy gates zeroed, vis labels set to zero.
  Earlier frames retain anchors; wrist view and ground-truth physical labels stay intact.
- Safe close: dist <= radius + 0.065 m AND nearest-neighbor margin > 0.015 m.

## Online API
Create `SlidingWindowBuffer(L=4)` per episode stream. Build one batched frame with
state [B,32], proprio [B,23], visual pooled RGB [B,96], observed validity [B].
Missing anchors must be zeroed just as in `Batches.batch`.
Call `buffer.push(frame, reset=True)` at episode/retry boundaries; this fills all
four slots with the current frame. Thereafter call push exactly once per observed
camera frame and pass its returned sequence to the JIT-compiled `sample_actions`.
The host convenience method is `sample_actions_online(..., frame, buffer, reset=...)`.
Never carry a fast-weight W between calls or update the buffer inside the ODE loop.

## Validation and launch
`source source/env.sh`; use the existing OpenPI venv at `$policy/.venv/bin/python`.
Run `source/test_seq_physttt_v2.py`. `tests.json` records each assertion and timing.
Safe-label statistics use the first 500 deterministic training-sampler examples
(seed 20261129); the literal first 500 manifest frames are all reset (R) actions.
Strict zero output projections block action gradients to the interior at step 0;
causal action-gradient testing therefore uses nonzero readouts representing the
first learned update, without auxiliary losses or straight-through estimators.

Launch: `nohup setsid bash source/start_h800.sh > training.log 2>&1 < /dev/null &`.
`train.pid`, `train/model-info.json`, `train/progress.json`, `train/metrics.jsonl`,
`train/config.json`, and `train/checkpoints/` are the authoritative run artifacts.
