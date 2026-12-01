# A6-v3: SeqPhysTTT-Rel-v3-pi0.5

All generated files, caches, logs and checkpoints are contained in this directory.
A5 source copies are byte-identical to their read-only originals (reference-sha256.json).

Repairs:
- compute_loss passes train=train into the standard OpenPI preprocessor after RGB cutout.
- One independent 5 mm center / 2 mm radius Gaussian error is shared by all four frames; neighbor jitter/drop regularization is preserved. Physical labels use clean anchors.
- encode_frame calls the unchanged A5 32-D encoder; basket is separately available in proprio.
- write_hidden sees only proprio and projected pooled RGB. Anchor channels, legacy gates and observed cannot affect gamma. Cutout and 85 mm / 20 mm sigmoid self-occlusion supply soft BCE labels; gate_override is retained for causal interventions.
- Training windows use stride=4. Auxiliary weights are vis=.02, safe=.02, phase=.015, dist=.02; safe envelope radius+.065 m, clearance strictly >.015 m.

Online contract: SlidingWindowBuffer.push is called once per policy invocation, every four environment steps, and reset at episode boundaries. Each invocation starts at W0 and scans exactly four frames; no fast weights persist across invocations or denoising steps.

Validation: source/test_seq_physttt_v3.py runs in the read-only OpenPI venv, records tests.json, and seals all source hashes on success. start_h800.sh refuses to train unless every test passed and every source hash still matches. The large-model tests load official pi05_base, verify zero initialization and exactly two appended prefix tokens, and measure causal PH-FM action gradients into earlier pk/pv/write gates while the last two writes are frozen.

Training: CUDA_VISIBLE_DEVICES=0,1, micro-batch=32 (effective batch=64), steps=20000, first checkpoint=2000, checkpoint interval=4000, seed=20261129. Start via nohup setsid; train.pid, training.log and train/progress.json are the monitoring records. This run starts from the official pi05_base, not an A5 trained checkpoint.
