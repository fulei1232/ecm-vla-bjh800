# A6: SeqPhysTTT-SelfCheck-pi0.5

All generated code, assets, caches, logs and checkpoints live in this directory. Reference source/assets are fingerprinted in `reference-sha256.json`. Prepared episode arrays and official pi05_base parameters are opened read-only. No other host or historical run is modified.

## Architecture

`source/seq_physttt_pi0.py` inherits OpenPI Pi0 with pi05=True. A learned 64x64 W0 is broadcast to Bx64x64; `lax.scan` applies four causal gated delta-rule writes. Keys are L2 normalized, eta=.08, decay=.02. With gamma=0 the matrix is returned exactly unchanged. Optimization barriers preserve identical floating-point operation boundaries for batched scan and online updates. Values are stopped in the reconstruction target exactly as specified; the value projection also feeds the learned visual gate, supplying its action meta-gradient without a straight-through estimator.

The full feature is 32-D relational state + 48-D four-band Fourier PE + explicit missing-anchor indicator. Pure proprioception is 8 normalized joint/gripper values + 3 TCP position + 6 rotation entries + 3 TCP velocity + 3 basket-relative values (23-D). It cannot depend on target geometry. Legacy handwritten visibility and phase channels are cleared. Historical images produce only 4x4 pooled RGB summaries of both cameras, followed by a learned projection. Only current stereo RGB enters PaliGemma/SigLIP.

Learned write gate uses full features, value features and the same-frame visual embedding. The physical self-check head fuses current pooled visual embedding, final memory readout and proprioception, and predicts safe-close, transport phase and positive distance. Phase modulates the memory before both zero-initialized output projections.

The two zero-initialized memory prefix residual tokens are added to the first two EXISTING PaliGemma image-prefix positions. Appending unmasked zero tokens would violate exact pi05 identity by changing softmax normalization. Sequence length, masks and positions are unchanged. Step-zero identity means the action flow vector at identical inputs/time; PH-FM intentionally retains the physical 8-D noise/ODE mask and weighted loss, which differ from unmodified OpenPI's generic objective.

`reset_memory(B, previous, reset_mask)` resets selected episodes/retries to W0. `online_step(frame, W, reset_mask=...)` performs one write. `sample_actions(..., frame=frame, memory=W, reset_mask=..., return_state=True)` returns `(actions, next_W, checks)`; memory is updated once per camera frame, outside the ODE denoising loop. Never carry W across an episode or retry without resetting.

## Data and supervision

Unspecified/corrupted values in the request are resolved as L=4, stride=1, tail-occlusion probability=.30 for S episodes, K uniformly in {1,2}, D=64, batch=64, microbatch=32, seed=20261128. Episode starts are left padded by their first frame; windows never cross episodes. Pick mixtures remain D=32/S=23/R=9 as in the reference.

A 64..128 pixel black rectangle is placed in the fixed camera of every masked tail frame. The current fixed-camera image enters PaliGemma with that rectangle; wrist images remain intact. The same masked history frames have target/neighbor anchor channels zeroed and observability labels zeroed. Proprioception, basket vectors and ground-truth physical supervision remain intact. No extra image augmentation repaints the black blocks.

Safe-close labels are `distance <= radius + .015 m AND nearest neighbor clearance > .010 m`, with clearance `neighbor_center_distance - neighbor_radius - .035 m`. These are explicit dataset label constants because numerical thresholds were absent from the request. Phase is an offline demonstration-event label: closed jaw <.45 within .11 m latches transport until jaw >=.65. Prepared arrays have no contact sensor label; this is weak phase supervision, never an online rule or network input. Distance/safe/phase losses are masked for return-only episodes. Visibility is supervised across all frames, with non-pick/no-anchor visibility zero.

Loss = PH-FM + .05 visibility BCE + .05 safe BCE + .03 phase BCE + .05 distance Huber(delta=.1 m). Every component, all four mean predictions, global gradient norm and PK/PV/gate gradient norms are finite-checked every step and written to `train/progress.json` and `train/metrics.jsonl`.

## Validation and lifecycle

`source/test_seq_physttt.py` tests exact freeze, exact scan/online equivalence, reset, output domains, anchor-independent queries, causal prefixes, 1024-step stability, actual prepared-data tail augmentation, official pi05_base bitwise step-zero flow identity, and real PH-FM action-loss gradients to the separate first two write steps when the last two are frozen. The causal-gradient test opens readout weights to represent a learned step: exact zero readouts necessarily give zero action gradient into memory at initialization. No auxiliary loss is included in this causal-gradient test.

`source/env.sh` redirects runtime caches and temporary files into this directory. `source/start_h800.sh` takes a run-local flock and launches 20,000 steps on CUDA 0,1. Full AdamW fine-tuning, LR warmup=500, peak=2.5e-5, final=2.5e-6, EMA=.999, first checkpoint=100, then every 1000, keep every 5000. `source/train_supervisor.py` requires green tests, verifies reference fingerprints, records source hashes/PIDs and success/failure. Launch with nohup+setsid; stdin detached and all output redirected locally.
