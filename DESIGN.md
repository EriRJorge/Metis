# MNM Benchmark and Snapshot Replay — Design

**Status: approved proposal, not an as-built description.** The repository implementation differs materially from several sections below, including input encoding, Phase 2 task design, cost matching, and tuning protocol. Do not treat this document as evidence those items were implemented; use the equation-by-equation [audit report](AUDIT_REPORT.md) for verified behavior and deviations. The authoritative supplied equations are in [docs/MNM_SPEC.md](docs/MNM_SPEC.md).

## 1. Scope and invariants

- Implement the supplied equations and falsifiable Table III hypotheses; do not present any hypothesis as a measured result.
- Use Python 3.11+ and local `numpy`, `scipy`, `matplotlib`, and `pytest` only. No external network, API, GPU, paid service, or secret is required.
- Use deterministic seeds, record configuration and run metadata, and report actual observations, including losses, regressions, null effects, and infeasible matching configurations.
- Keep task data streaming: retain model state and metrics, not prior-task examples. Validation/test partitions are not replay buffers.
- In Live Python mode the browser renders only snapshots returned by the Python process; static mode keeps the separately labeled offline illustration and can load recorded snapshots.
- Phase 4 is a separate real-data demonstration using the locally packaged handwritten-digits dataset: T₁={0,1}, T₂={2,3}, T₃={4,5}, one shared six-class readout, and no prior-task training examples retained or replayed. It does not replace the synthetic Phase 1–3 benchmark matrix.
- scikit-learn is used only to load its packaged `load_digits` data; the loader uses no runtime network access. The graph, readout, and HTTP bridge remain CPU-only and use NumPy plus Python's standard library.

## 2. Input encoding

For a `D`-feature example `x`, fit `μ_r` and `s_r = max(std_r, 10⁻⁸)` on the **T₁ training partition only**, then freeze them for all tasks and methods:

`z_r = (x_r − μ_r) / s_r`, `u_r = tanh(z_r)`.

Create two fixed sensory nodes per input feature, with clamped activations:

`a_(r,+) = max(0, u_r)`, `a_(r,−) = max(0, −u_r)`.

This nonnegative signed-pair encoding preserves sign and magnitude without using labels or test statistics. Sensory-node positions and identities are deterministic and fixed; they are not coalesced or moved. All methods receive the same encoded vector in the same feature order.

## 3. Graph forward pass and output readout

For one example, clamp sensory activations and perform one synchronous graph propagation sweep using equations (4)–(6). For every non-sensory node `j`, compute the incoming weighted sum and mass-dependent threshold, then apply sigmoid. All activations in a sweep read the previous sweep's state; edge iteration order must not change the result.

Let `V_h` denote active non-sensory nodes. A trainable linear readout produces logits:

`ℓ_c = b_c + ∑_(j ∈ V_h) q_(j,c) a_j`, for `c = 1,…,K`.

The output probabilities are `softmax(ℓ)` and prediction is `argmax_c ℓ_c`; no task identity is supplied at inference. The output-weight vector used by the coalescence compatibility gate is `w_out,j = (q_(j,1),…,q_(j,K))`. On merge, macro readout weights are the sum of child readout weights; the archived child values remain intact.

## 4. Loss, gradients, learning, and conflict history

Use multiclass cross-entropy for labeled example `(x,y)`:

`L(x,y) = −log softmax(ℓ(x))_y`.

Update readout weights and biases by deterministic mini-batch SGD on cross-entropy (fixed batch order, no momentum):

`q ← q − η_q ∇_q L`, `b ← b − η_q ∇_b L`.

Graph synaptic weights follow the specification's metabolic/Hebbian update (11), followed by the stated pruning rule; do not add an unreported gradient term to that equation. Positions follow the specification's force update (9). The cross-entropy gradient for node `j`'s output-weight row is:

`g_j(t) = ∂L/∂q_j = a_j(t) · (softmax(ℓ(t)) − one_hot(y)) ∈ ℝ^K`.

This fixed `K`-dimensional readout-gradient vector feeds the fission conflict metric. Maintain a FIFO history `H_j` of the most recent **32 per-example gradients** for each active macro-node, appending one gradient per supervised example and evicting the oldest beyond 32. A restored child receives its archived history plus its allocated post-merge gradients as specified below. Evaluate conflict over the history with exponential age decay `r=0.9`: for a history of length `n`, `ĝ_s = r^(n−s) g_s`, oldest to newest; compute equation (16)'s ratio using these `ĝ_s`. If the denominator is zero, define conflict as zero. The running error variance uses equation (16), with error `e_j = L(x,y)` and fixed `ρ=0.1`; maintain its corresponding running error mean `ē_j` per node.

Apply the supplied coalescence criteria, EWMA persistence window `T_w=32` graph ticks, and thresholds selected only within the equal validation budget. The EWMA uses `ā_ij(t)=0.9 ā_ij(t−1)+0.1 a_i(t)a_j(t)`. Apply fission only when its specified contradiction criterion and `m_k>1` both hold.

## 5. Phase 2 evaluation: class-incremental

Use **class-incremental** evaluation: T₁, T₂, and T₃ introduce disjoint class groups (classes 0–2, 3–5, and 6–8 respectively) under a shared nine-class output head. No task ID or task-specific output mask is provided at train or test time. After each task, evaluate on the held-out test partitions of every class group seen so far. At the end of T₃, report T₁ accuracy, each task's accuracy, average backward transfer, and forgetting using the same stored test partitions. Do not retain or replay any training examples from previous tasks.

## 6. Non-destructive merge archive and exact split accounting

Every merge creates an immutable archive record keyed by macro-node ID. It stores:

- Schema version, tick, macro ID, child IDs, child masses, activations, error means/variances, gradient histories, labels used only for offline metric analysis (never model inference), and full child positions at merge.
- Each child's complete directed incident-edge state: edge ID, source and target child/external node IDs, direction, connectivity bit, exact signed weight, and the edge's external endpoint ID. Store all incident edges, including disconnected/pruned edges retained in child state, and distinguish edges shared by both children from child-only edges.
- Macro position, mass, activation and readout weights at merge; the merged external neighborhoods; and a per-edge/per-readout post-merge update ledger initialized to zero.

The canonical on-disk representation is JSON-compatible and versioned. Child nodes remain in the node table as inactive records; the archive is additive and never replaces or deletes their original state.

**Post-merge weight division on fission:** for each macro edge/readout scalar, let `w_i⁰` and `w_j⁰` be the exact archived child weights (zero if that child had no such edge), and let `Δw = w_k(now) − (w_i⁰+w_j⁰)` be the macro's net post-merge change. Restore each child scalar as:

`w_i(now) = w_i⁰ + (m_i/(m_i+m_j)) Δw`, `w_j(now) = w_j⁰ + (m_j/(m_i+m_j)) Δw`.

Thus the restored sum equals the current macro scalar, and the archive makes both original child weights recoverable. Recreate a child edge if its allocated value is nonzero; apply the normal prune threshold only after both child records and their split event have been recorded. Apply the same division to post-merge readout-weight changes.

**Post-merge position division:** archive `p_i⁰`, `p_j⁰`, and `p_k⁰`; let `Δp=p_k(now)−p_k⁰`. First restore `p_i⁰+Δp` and `p_j⁰+Δp`, so learned macro translation is inherited by both children and their mass-weighted center follows the macro. Then apply equation (17)'s symmetric fission offsets `+δ û` and `−δ û`, with deterministic `û` from the archived child axis (a fixed coordinate axis if coincident). This explicitly prioritizes the specified equation (17) displacement; for unequal child masses the symmetric hysteresis offsets can shift the pair's center of mass, which must be recorded rather than silently corrected.

**Gradient and error division:** allocate the macro's post-merge per-example readout gradient vector to children in the same mass fractions used for weights; append allocated vectors to each child's own archived 32-entry history and retain only the newest 32. Restore archived error statistics and update them with each child's allocated error contribution; record both pre- and post-split statistics. This keeps conflict evidence auditable and prevents history loss during unpacking.

## 7. Merge cooldown

Displacement alone is insufficient. After fission, store a cooldown record for the exact restored child pair, with `eligible_tick = split_tick + 32`. Reject that pair in the merge gate while `current_tick < eligible_tick`, even if all three coalescence criteria pass. At or after eligibility, the ordinary spatial, EWMA, and cosine gates apply; cooldown does not bypass or relax any gate. Persist cooldown records in snapshots and clear only after expiry or an explicit recorded merge.

## 8. Fair parameter and MAC matching

Use one explicit accounting convention, applied to all methods and reported in raw metrics.

For a two-layer baseline with `D_enc=2D` encoded inputs, hidden width `H`, and `K=9` classes, let `A = nnz(W₁)+nnz(W₂)` be the number of active weight connections. Count all active biases:

`P_baseline = A + H + K`; `M_baseline = A` MACs per example.

Fixed MLP masks do not change. Dynamic Sparse starts with the same two mask counts and total active weights as its paired Fixed MLP and SET prune/regrow preserves each layer's active count; its MAC count is therefore identical at every checkpoint.

For MNM, let `V_h` be active non-sensory nodes, `E_h` be active directed edges traversed in one synchronous inference sweep, `d` the spatial dimension, and `K` output classes. Count edge weights, readout weights/biases, learnable node coordinates, and structural mass scalars as active model parameters:

`P_MNM = E_h + K·V_h + K + (d+1)·V_h`.

Count one MAC-equivalent per coordinate product in the squared-distance calculation (`d` per traversed edge), one per activation-distance product, and one weighted accumulation per edge; count one per readout weight:

`M_MNM = (d+2)·E_h + K·V_h` MAC-equivalents per example.

The `exp`, sigmoid, threshold, comparisons, force updates, and archive storage are not MACs; report their FLOPs/runtime and archive/memory cost separately rather than hiding them in the MAC figure. Sensory-node fixed coordinates and IDs, inactive archive records, and masks/pointers are not active parameters; report archive bytes separately.

Choose integer architecture/topology sizes before training so the three methods have **exactly equal** `(P,M)` at initialization. For each MNM `(V_h,E_h)` candidate, set the MLP/Dynamic Sparse active weight budget to `A=M_MNM` and require `P_baseline=P_MNM`; distribute the exact active weight count across the two MLP matrices by a deterministic mask rule. If no feasible integer triple exists for a dataset, report matching as infeasible and do not claim a matched comparison; do not round counts or silently change the definition. As MNM merges, report actual reduced active parameters and MACs at each checkpoint alongside accuracy.

Equal tuning budget: each method receives exactly **32 pre-registered hyperparameter configurations**, the same three validation seeds, the same training examples/order, maximum optimizer/example updates, and metric evaluations. The sweep space (including method-specific structural thresholds) is fixed before test results are exposed. Select by mean validation accuracy with validation MAC as the preregistered tie-breaker; use test partitions only for final reporting. Do not enlarge one method's sweep or tune to make MNM win.

## 9. Snapshot log and energy reporting

The Python runner records a sequence of JSON-compatible snapshots with monotonically increasing tick, all active nodes/edges, archive records, and structural events. Each tick separates:

1. `U_before`
2. `U_after_position`: after force-driven position integration (continuous kinematic contribution `ΔU_position`)
3. `U_after_learning`: after Hebbian/readout updates but before pruning (`ΔU_learning`)
4. `U_after_pruning`: after edge pruning (`ΔU_pruning`)
5. `U_after_structure`: after merge/fission (`ΔU_merge` and/or `ΔU_fission`)

Record signed changes; do not assert monotonic descent or label the function a proven Lyapunov function. Equation (18) is retained as the supplied specification, but its stated terms are not the exact potential of the activation-dependent attraction and softened repulsion in equations (7)–(8). To meet the implementation requirement that `U(t)` correspond to the integrated force field, the runtime reports the force-consistent antiderivative

`U_force = Σ_(i,j) α a_i a_j max(0,w_ij) [d_ij − ε ln(1+d_ij/ε)] − Σ_(i<j) β [ln(1+d_ij/ε) + ε/(d_ij+ε) − 1]`.

This is an instantaneous diagnostic for fixed activations and weights; their subsequent updates can change it in either direction. Static Snapshot Mode in the HTML console is read-only: it loads a recorded snapshot (automatically when served over HTTP, or through the file picker) and exposes no browser-side model simulation. Live Python mode sends control requests to the local Python process and renders returned graph snapshots only.

## 10. Approval gate

The approval gate was cleared before implementation. This document preserves the approved target design for traceability; unimplemented requirements remain open rather than being implied as delivered.
