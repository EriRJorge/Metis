# MNM Benchmark Summary

Prototype results on synthetic tasks; 5 seeds ([7, 8, 9, 10, 11]), reported as mean ± sample SD.
These results are not evidence of general performance or superiority.

## Table III — Prototype observations

| Phase / system | Accuracy / NMI | Retention / forgetting | Structural metrics |
|---|---:|---:|---:|
| Phase 1 synthetic clustering | NMI 0.843 ± 0.000 | compression 0.040 ± 0.000 | 10.000 ± 0.000 nodes, 10.000 ± 0.000 edges |
| Phase 2 Fixed-Topology MLP | T₃ accuracy 0.951 ± 0.032 | T₁ after T₃ 0.864 ± 0.070; BWT -0.040 ± 0.045 | forgetting 0.084 ± 0.092 |
| Phase 2 Dynamic Sparse | T₃ accuracy 0.949 ± 0.026 | T₁ after T₃ 0.862 ± 0.072; BWT -0.061 ± 0.041 | forgetting 0.131 ± 0.074 |
| Phase 2 MNM Prototype Graph | T₃ accuracy 0.958 ± 0.033 | T₁ after T₃ 0.964 ± 0.020; BWT -0.019 ± 0.016 | forgetting 0.036 ± 0.020 |
| Phase 3 Full MNM | accuracy 0.956 ± 0.042 | forgetting 0.347 ± 0.058 | 273.800 ± 2.683 nodes; 3853.800 ± 170.739 edges |
| Phase 3 No distance decay | accuracy 0.951 ± 0.037 | forgetting 0.360 ± 0.051 | 269.400 ± 2.881 nodes; 3838.000 ± 270.499 edges |
| Phase 3 No compound coalescence | accuracy 0.951 ± 0.037 | forgetting 0.351 ± 0.029 | 279.000 ± 0.000 nodes; 1685.600 ± 85.538 edges |
| Phase 3 No fission | accuracy 0.960 ± 0.043 | forgetting 0.302 ± 0.085 | 193.000 ± 2.739 nodes; 911.600 ± 40.035 edges |

### Baseline accounting

Fixed MLP and Dynamic Sparse are matched to each other in layer shape, active weights, active parameters, and MACs. MNM is **not** parameter- or MAC-matched: its Phase 2 classifier is a growing labeled-prototype graph. Do not interpret this as a fair three-way efficiency comparison.

| Baseline | Active parameters (mean ± SD) | MACs/sample (mean ± SD) |
|---|---:|---:|
| Fixed-Topology MLP | 73.800 ± 2.168 | 54.800 ± 2.168 |
| Dynamic Sparse | 73.800 ± 2.168 | 54.800 ± 2.168 |

The Phase 3 fission error stream is intentionally alternating and is a structural stress test, not a learned-error evaluation.
See `AUDIT_REPORT.md` for deviations, scope limits, and verification commands.
