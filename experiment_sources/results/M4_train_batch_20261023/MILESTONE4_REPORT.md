# Milestone 4 train teacher diagnostics

Formal: `True`; boundaries: 6/6

| Task | boundaries | positive | negative | >2SE | split-half | SNR |
|---|---:|---:|---:|---:|---:|---:|
| BinFill | 6 | 1.000 | 0.000 | 1.000 | 0.9782 | 5.679 |

## Review cases

Cases are descriptive; inspect the stored parquet row and candidate frame before interpretation.

- positive teacher gain candidate: BinFill ep1 F80, gain=0.00432912, candidate=0
- positive teacher gain candidate: BinFill ep0 F352, gain=0.00239465, candidate=2
- positive teacher gain candidate: BinFill ep2 F208, gain=0.00184152, candidate=4
- positive teacher gain candidate: BinFill ep2 F624, gain=0.00138958, candidate=0
- positive teacher gain candidate: BinFill ep0 F112, gain=0.000734349, candidate=4
- positive teacher gain candidate: BinFill ep1 F240, gain=0.000542864, candidate=5
