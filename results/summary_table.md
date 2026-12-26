# MNM Benchmark Summary

Results are from the recorded local run; values are not claims of general performance.

## Table III — Experimental results

| Phase / system | Accuracy / NMI | Retention / forgetting | Structural metrics |
|---|---:|---:|---:|
| Phase 1 clustering | NMI 0.778 | compression 0.250 | 15 nodes, 32 edges |
| Phase 2 Fixed-Topology MLP | T₃ accuracy 0.694 | T₁ after T₃ 0.389; BWT 0.083 | forgetting -0.111 |
| Phase 2 Dynamic Sparse | T₃ accuracy 0.667 | T₁ after T₃ 0.333; BWT 0.056 | forgetting -0.056 |
| Phase 2 MNM Prototype Graph | T₃ accuracy 1.000 | T₁ after T₃ 0.944; BWT -0.014 | forgetting 0.028 |
| Phase 3 Full MNM | accuracy 1.000 | forgetting 0.056 | 153 nodes, 362 edges, 23 merges, 23 splits |
| Phase 3 No distance decay | accuracy 1.000 | forgetting 0.083 | 153 nodes, 524 edges, 9 merges, 9 splits |
| Phase 3 No compound coalescence | accuracy 0.972 | forgetting 0.167 | 153 nodes, 700 edges, 0 merges, 0 splits |
| Phase 3 No fission | accuracy 0.972 | forgetting 0.083 | 139 nodes, 622 edges, 14 merges, 0 splits |

Baseline shape/density matches are recorded as active parameters and per-sample MACs:

| Baseline | Active parameters | MACs / sample |
|---|---:|---:|
| Fixed-Topology MLP | 73 | 54 |
| Dynamic Sparse | 73 | 54 |
