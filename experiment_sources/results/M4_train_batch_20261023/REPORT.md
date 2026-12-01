# V-B teacher probe

Status: formal analysis.
Completed boundaries: 6/6. Teacher: FP32.

| Task | k | S1 | SNR | Top-1 | Sensitive | P2 | P3 |
|---|---:|---:|---:|---:|---:|---|---|
| BinFill | 1 | 0.978 | 5.68 | 0.719 | 0.833 | True | True |
| BinFill | 2 | 0.975 | 1.05 | 0.833 | 0.833 | False | False |
| BinFill | 4 | 0.975 | 13.1 | 0.8 | 0.8 | False | False |

## Limits

- FP32 teacher only; BF16 cache equivalence failed.
- selected on even seeds, evaluated on odd only; excluded from fixed-pool reliability and symmetric xfit
- Smoke and incomplete runs never receive formal P2/P3 conclusions.
- No value predictor or full manager is authorized by V-B alone; V-A remains necessary.

Per-offset/seed losses remain in labels/*.parquet. Re-run this script to recompute all discount sensitivities.
If every k fails reliability, the plan requires the registered 20-boundary S=64 repeat before rejecting the approach.
