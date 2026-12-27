# MNM Scientific Rigor and Reproducibility Audit

**Audit date:** 2026-12-26  
**Verdict:** The repository is reproducible as a CPU-only research prototype, but it is **not ready to support peer-reviewed claims that MNM outperforms baselines**. Important comparison, task-design, and validation gaps remain and are listed below. Do not present the synthetic or prototype-memory accuracy results as a fair three-way efficacy comparison.

## Scope and verification

The audit inspected the supplied specification, `MNMGraph`, both MLP baselines, all experiment entry points, tests, result-generation code, documentation, and generated outputs.

Verified environment: Python 3.14.2 on Windows 11, CPU-only AMD Ryzen 7 5825U (8 cores / 16 logical CPUs), 13.8 GiB reported physical memory. The locally available Python launcher did not provide Python 3.11, so this audit does **not** claim a fresh Python 3.11 validation.

The five direct dependencies are pinned in `requirements.txt`. A new Python 3.14 virtual environment was installed with `pip --no-cache-dir`; the install completed without warnings. The default full five-seed synthetic benchmark completed in that environment. The final suite passed **25 tests** (`python -m pytest -q`).

## Equation (1)–(18) implementation crosswalk

| Eq. | As-built behavior | Fidelity / deviation |
|---|---|---|
| (1) | `FixedMLP` uses a masked `tanh` hidden layer and a linear logits layer. | Not a literal repeated-`σ` network; the linear output is a classifier logits head. |
| (2) | `Node` stores ID, arbitrary-dimensional position, mass, constituents, activation, role and diagnostics. `Edge` stores directed connectivity and signed weight. | Represented by Python dictionaries/dataclasses rather than separate `P`, `W`, `M` arrays. Connectivity is an integer bit. |
| (3) | `MNMGraph.distance()` is Euclidean norm over node positions. | Faithful. |
| (4) | `propagate()`/`activate()` sum signed connected-edge contributions and use `exp(-d/λ)`. The no-distance-decay ablation sets effective `λ=∞`. | Faithful with the explicit ablation; inputs are clamped and propagation is synchronous. |
| (5) | Incoming signals are summed, then the mass threshold and optional stimulus are applied. `θ(m)=θ₀+s·log1p(m−1)`. | No separate bias term in graph pre-activation; the stimulus is an additive experimental input. |
| (6) | Logistic sigmoid is used with input clipped to `[-60,60]` for numerical stability. | Sigmoid, not a hard threshold. |
| (7) | Positive edge weights produce activation-scaled attraction with fixed `ε=10⁻⁶`. | Integrated as a discrete step; reciprocal directed edges each contribute a force. Input nodes do not move. |
| (8) | Pairwise repulsion uses softened distance `d+10⁻⁶` and is evaluated once per unordered node pair. | Numerical softening is fixed, not configurable. |
| (9) | `step()` performs explicit-Euler position updates scaled by `learning_rate / mass`. | Discrete update, not a continuous ODE solver; no velocity/momentum state. |
| (10) | Active pairs inside the growth radius and above the activation-product threshold get directed edge(s) initialized to `w₀=0.1`. | Both directions are grown. A new edge participates in the same tick's learning/pruning pass; `w₀` is fixed. |
| (11) | Hebbian update plus distance-scaled signed decay, clipping to `[-1.5,1.5]`, then pruning below `τ_prune`. | Implements the equation with explicit clipping. Distance decay remains in the metabolic term even when the signal-decay ablation is selected. |
| (12) | Merge macro mass is the sum of child masses. | Faithful; regression test uses unequal masses. |
| (13) | Merge position is the mass-weighted center. | Faithful. |
| (14) | Connected active incoming/outgoing child edges are mapped to the macro; self/child connections are excluded. | Disconnected child edges are preserved in the archive but excluded from active neighborhood aggregation. This audit fixed aggregation that had included disconnected weights. |
| (15) | Shared connected directed weights are summed, for both incoming and outgoing neighborhoods. | Faithful to the incoming rule and its outgoing analogue; disconnected weights no longer contaminate sums. |
| (16) | Error variance uses `ρ=0.1`; the running mean is updated before computing the residual. Gradient conflict uses up to 32 gradients with age decay `0.9`. | The mean-update order is one valid implementation choice but differs from residual-against-previous-mean variants. Pair activation is recomputed from a rolling 32-tick history starting from zero, rather than an unbounded recursive EWMA. |
| (17) | Fission restores archived children, original child masses/state/edges, allocates post-merge updates by mass, and applies a 32-tick child-pair cooldown. | Uses restored child masses rather than optional floor-half mass partition. `split_displacement=δ` is split as `±δ/2` (total added separation δ), whereas the displayed equation writes `±δ` (total added separation 2δ). A test-only `force=True` bypasses contradiction gates. |
| (18) | `potential_energy()` reports the force-consistent antiderivative documented in the spec, not the supplied equation (18). | It is diagnostic for fixed activations/weights, and not a convergence proof. Discrete updates, learning, pruning and structural jumps need not decrease it. |

Further implementation details are in `docs/MNM_SPEC.md`; the approved target design is retained in `DESIGN.md` but explicitly marked as **not an as-built description**.

## Reproducibility and statistical reporting

- Every experiment CLI accepts `--seed` and `--seeds`; default is five consecutive seeds, and fewer than three are rejected. `seed_everything()` initializes Python `random`, NumPy's legacy RNG, and a run-local `numpy.random.default_rng`; derived data/model streams use deterministic seed offsets.
- `run_all.py` stores per-seed metrics and aggregates means with **sample standard deviation** (`ddof=1`). The snapshot is explicitly the first seed's representative graph, not an averaged graph.
- Ablation variants now use the same synthetic task data within a seed. Phase 4 resets hidden activations between examples so evaluation predictions do not depend on the previous test example.
- `requirements.txt` pins NumPy 2.3.5, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.2.0, and scikit-learn 1.10.0. The packaged digits loader requires scikit-learn; its data are included in the installed package.
- Figures use a colorblind-oriented blue/orange/green/vermilion palette, report task settings and seed count, show mean ± sample-SD intervals, and include axes/units/legends/captions. Summary tables are generated from the same raw metrics JSON, not manually entered scores.
- Hardware, package versions, Python/platform, seed list, CPU designation and total runtime are written into `results/metrics.json`.

### Measured runs

| Run | Seeds | Outcome |
|---|---:|---|
| Full synthetic benchmark | 7–11 | 881.78 s (14 min 42 s); Phase 1 final `N=10.0 ± 0.0`, compression `0.040 ± 0.000`, NMI `0.843 ± 0.000`. |
| Phase 2 Fixed MLP | 7–11 | T₁ after T₃ `0.864 ± 0.070`; T₃ accuracy `0.951 ± 0.032`; BWT `−0.040 ± 0.045`. |
| Phase 2 Dynamic Sparse | 7–11 | T₁ after T₃ `0.862 ± 0.072`; T₃ accuracy `0.949 ± 0.026`; BWT `−0.061 ± 0.041`. |
| Phase 2 MNM prototype graph | 7–11 | T₁ after T₃ `0.964 ± 0.020`; T₃ accuracy `0.958 ± 0.033`; not a fair matched comparison. |
| Phase 3 full MNM / no fission | 7–11 | Full MNM accuracy `0.956 ± 0.042`, forgetting `0.347 ± 0.058`, event rate `11.933 ± 0.580` per tick; no-fission accuracy `0.960 ± 0.043`, forgetting `0.302 ± 0.085`. |
| Packaged-digits benchmark | 7–11 | 804.53 s (13 min 25 s); T₁ accuracy `0.656 ± 0.231` after T₁ fell to `0.000 ± 0.000` after T₃; T₃ accuracy `0.499 ± 0.006`. 812 training examples per seed, 90/90/91 test examples by task. |

## Fair-baseline and integrity audit

The Fixed MLP and Dynamic Sparse baselines have the same `2→16→3` dimensions, identical initialization masks within each seed, the same examples/order, learning rate `0.035`, batch size `32`, and equal epoch counts (2 quick / 6 full). Dynamic Sparse rewires after each epoch and preserves per-layer mask counts; their bias counts also match. The reported baseline convention counts active weights plus biases as parameters and active weights as MACs/sample.

**This does not match MNM to those baselines.** Phase 2 MNM adds labeled class-center prototypes and predicts by nearest prototype; it has no trained readout and does not undergo the same training updates. Prototype-node count is structural memory, not the dense baseline's parameter count. Current runs have no equal parameter/MAC budget for MNM, no preregistered equal-budget hyperparameter sweep, and no separate validation-set model selection.

Other validity limits:

1. Phase 1 seeds graph edges/functional signatures using synthetic cluster labels. It is not a blind unsupervised discovery experiment. The requested k-means and spectral-clustering baselines on a shared co-activation matrix are **not implemented**.
2. Phase 2 uses three synthetic distribution shifts but reuses labels 0–2 in every task; it is not disjoint-class continual learning. Its high MNM prototype scores are therefore not evidence of learned retention.
3. Phase 3 retains each synthetic training point as a graph node and injects deliberately alternating errors to stress fission. Its nearest-neighbor accuracy and structural event counts are not a matched learned-model ablation.
4. Phase 4 is class-incremental over packaged 8×8 digits 0–5 and supplies genuine cross-entropy/readout gradients to graph diagnostics, but it scales the 64 pixel inputs by `1/16` (not the approved signed-pair standardized encoding), performs one-example online readout updates (not mini-batch SGD), and is small. In the full five-seed run, T₁ accuracy fell from `0.656 ± 0.231` after T₁ to `0.000 ± 0.000` after T₃, and T₃ accuracy was `0.499 ± 0.006`, near chance; this is a negative result, not evidence of continual-learning retention.
5. No controlled wall-clock, peak memory, energy, or FLOP comparison is implemented. There is no formal convergence/stability proof, broad dataset validation, or independent replication.
6. Five seeds and standard deviations are descriptive only; no inferential hypothesis tests or confidence intervals are reported. Python 3.11 specifically was unavailable for this audit.
7. Energy telemetry records before/position/learning/pruning stages and records merge/fission stages when those events occur; it does not emit a separate no-op structural-stage record on every tick.

## Invariants and fixes

The tests cover distance decay, signed propagation, mass-inertia forces, all three independent merge-gate rejection cases, mass conservation and center of mass, non-destructive constituent/edge archives, connected-only directed weight sums, no resurrection of pruned connections on fission, post-merge update division on fission, cooldown expiry, arbitrary embedding dimensions, Hebbian updates, energy-stage logging and attractive/repulsive energy formula sanity, deterministic seed streams, baseline budget preservation, HTTP access to the report, and order-independent Phase 4 evaluation. The audit corrected merge aggregation and fission restoration to respect connectivity while retaining archived records, fixed recursive class-label lookup for nested prototypes, and paired ablation inputs across variants.

## Independent reviewer commands

Run from the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe experiments\run_all.py --quick --seeds 3
.\.venv\Scripts\python.exe experiments\run_all.py
.\.venv\Scripts\python.exe experiments\phase4_real_data.py --quick --seeds 3
.\.venv\Scripts\python.exe experiments\phase4_real_data.py
```

The default `run_all.py` and Phase 4 commands use five seeds beginning at 7. The full run overwrites synthetic result artifacts with the five-seed full results; the quick command is an optional smoke check. Outputs to inspect: `results/metrics.json`, `results/summary_table.md`, four PNGs, `results/demo_snapshot.json`, `results/phase4_real_data.json`, and `results/phase4_demo_snapshot.json`.
