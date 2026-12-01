# Milestone 4 train teacher diagnostics

Formal: `True`; boundaries: 24/24

| Task | boundaries | positive | negative | >2SE | split-half | SNR |
|---|---:|---:|---:|---:|---:|---:|
| BinFill | 6 | 1.000 | 0.000 | 1.000 | 0.9782 | 5.679 |
| PatternLock | 6 | 0.833 | 0.167 | 0.500 | 0.9639 | 28.6 |
| PickHighlight | 6 | 1.000 | 0.000 | 1.000 | 0.998 | 31.5 |
| VideoUnmaskSwap | 6 | 1.000 | 0.000 | 0.500 | 0.9705 | 28.79 |

## Review cases

Cases are descriptive; inspect the stored parquet row and candidate frame before interpretation.

- positive teacher gain candidate: PatternLock ep2 F226, gain=0.00499277, candidate=5
- positive teacher gain candidate: PickHighlight ep2 F96, gain=0.00466676, candidate=0
- positive teacher gain candidate: BinFill ep1 F80, gain=0.00432912, candidate=0
- positive teacher gain candidate: PickHighlight ep0 F176, gain=0.00414777, candidate=2
- positive teacher gain candidate: PickHighlight ep0 F64, gain=0.00244765, candidate=1
- negative teacher gain candidate: PatternLock ep0 F80, gain=-0.000139702, candidate=2
- positive teacher gain candidate: PatternLock ep1 F111, gain=1.42846e-06, candidate=0
- positive teacher gain candidate: VideoUnmaskSwap ep2 F194, gain=1.14042e-05, candidate=1
- positive teacher gain candidate: PatternLock ep1 F79, gain=9.15234e-05, candidate=3
- positive teacher gain candidate: PatternLock ep0 F64, gain=0.000191619, candidate=2
