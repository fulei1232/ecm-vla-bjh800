# V-B teacher probe

Status: smoke / partial; no formal conclusion.
Completed boundaries: 1/1. Teacher: FP32.

| Task | k | S1 | SNR | Top-1 | Sensitive | P2 | P3 |
|---|---:|---:|---:|---:|---:|---|---|
| VideoUnmaskSwap | 1 | NA | -0.376 | NA | 1 | False | False |

## Limits

- FP32 teacher only; BF16 cache equivalence failed.
- selected on even seeds, evaluated on odd only; excluded from fixed-pool reliability and symmetric xfit
- Smoke and incomplete runs never receive formal P2/P3 conclusions.
- No value predictor or full manager is authorized by V-B alone; V-A remains necessary.

Per-offset/seed losses remain in labels/*.parquet. Re-run this script to recompute all discount sensitivities.
If every k fails reliability, the plan requires the registered 20-boundary S=64 repeat before rejecting the approach.
