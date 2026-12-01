# V-B teacher probe

Status: formal analysis.
Completed boundaries: 111/111. Teacher: FP32.

| Task | k | S1 | SNR | Top-1 | Sensitive | P2 | P3 |
|---|---:|---:|---:|---:|---:|---|---|
| BinFill | 1 | 0.991 | 33.7 | 0.822 | 0.6 | True | True |
| BinFill | 2 | 0.986 | 32.3 | 0.833 | 0.6 | True | True |
| BinFill | 4 | 0.986 | 46.8 | 0.72 | 0.64 | True | True |
| VideoUnmaskSwap | 1 | 0.972 | 8.12 | 0.634 | 0.9 | True | True |
| VideoUnmaskSwap | 2 | 0.969 | 10.1 | 0.833 | 0.9 | True | True |
| VideoUnmaskSwap | 4 | 0.975 | 6.28 | 0.682 | 0.909 | False | False |
| PatternLock | 1 | 0.983 | 25.4 | 0.61 | 0.619 | True | True |
| PatternLock | 2 | 0.971 | 24.4 | 0.667 | 0.619 | True | True |
| PatternLock | 4 | 0.989 | 33.5 | 0.762 | 0.619 | False | False |
| PickHighlight | 1 | 0.985 | 17.7 | 0.858 | 0.7 | True | True |
| PickHighlight | 2 | 0.988 | 13.7 | 0.767 | 0.7 | True | True |
| PickHighlight | 4 | 0.988 | 12.2 | 0.636 | 0.727 | True | True |

## Limits

- FP32 teacher only; BF16 cache equivalence failed.
- selected on even seeds, evaluated on odd only; excluded from fixed-pool reliability and symmetric xfit
- Smoke and incomplete runs never receive formal P2/P3 conclusions.
- No value predictor or full manager is authorized by V-B alone; V-A remains necessary.

Per-offset/seed losses remain in labels/*.parquet. Re-run this script to recompute all discount sensitivities.
If every k fails reliability, the plan requires the registered 20-boundary S=64 repeat before rejecting the approach.
