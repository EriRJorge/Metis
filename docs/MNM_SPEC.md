# The Metis Neural Model (MNM): Authoritative Specification

This document records the equations (1)–(18) and Table III supplied by the user from the finalized IEEE draft. It is the authoritative source for the Phase 0 design and subsequent implementation.

## Equations (1)–(18)

**(1) Fixed-layer baseline**

`h^(l+1) = σ(W^(l) · h^(l) + b^(l))`

**(2) Dynamic graph state**

`G(t) = (V(t), E(t), P(t), W(t), M(t))`

- Per-node state: position `p_i(t) ∈ ℝ^d`, structural mass `m_i(t) ∈ [1, ∞)`, constituent pointer set `C_i` (`∅` for atomic nodes).
- Incident edge state: sparse connectivity `c_ij(t) ∈ {0, 1}`, synaptic weight `w_ij(t) ∈ ℝ`.

**(3) Euclidean distance**

`d_ij(t) = ‖p_i(t) − p_j(t)‖₂`

**(4) Distance-modulated signal**

`S_{i→j}(t) = c_ij(t) · w_ij(t) · a_i(t) · φ(d_ij(t))`, where `φ(d) = exp(−d / λ)`.

**(5) Pre-activation**

`z_j(t) = ∑_{i ∈ N_in(j)} S_{i→j}(t) − θ_j(m_j)`

**(6) Activation**

`a_j(t) = σ(z_j(t))`

**(7) Attractive force**

`F_att,ij(t) = α · a_i(t) · a_j(t) · max(0, w_ij(t)) · (p_j(t) − p_i(t)) / (d_ij(t) + ε)`

**(8) Repulsive force**

`F_rep,ij(t) = −β · (p_j(t) − p_i(t)) / (d_ij(t) + ε)²`

**(9) Inertial position update**

`p_i(t+1) = p_i(t) + (η / m_i(t)) · ∑_{j ≠ i} (F_att,ij(t) + F_rep,ij(t))`

**(10) Proximity-gated synaptogenesis**

`(d_ij(t) < R_grow ∧ a_i(t) · a_j(t) > τ_grow) ⇒ c_ij(t+1) = 1, w_ij(t+1) = w_0`

**(11) Metabolic pruning and Hebbian update**

`w_ij(t+1) = w_ij(t) − γ · (1 + d_ij(t) / λ) · sign(w_ij(t)) + κ · a_i(t) · a_j(t)`

Prune if `|w_ij| < τ_prune`.

**Compound Coalescence Gate** — all three conditions are required:

1. `d_ij(t) < ε_merge`
2. Persistent co-activation EWMA `ā_ij > τ_persist` over window `T_w`
3. Output-weight cosine similarity `sim(i, j) = (w_out,i · w_out,j) / (‖w_out,i‖₂ · ‖w_out,j‖₂) > τ_sim`

**(12) Conserved mass**

`m_k = m_i + m_j`

**(13) Center of mass**

`p_k = (m_i · p_i + m_j · p_j) / (m_i + m_j)`

**(14) Merged neighborhoods**

`N_in(k) = (N_in(i) ∪ N_in(j)) \ {i, j}`; the analogous rule applies to `N_out(k)`.

**(15) Summed incoming weights and non-destructive pointers**

`w_uk = w_ui + w_uj ∀u ∈ N_in(k)`, with non-destructive child pointers `C_k = {i, j}`.

**(16) Contradiction metrics**

Running error variance:

`V_k(t+1) = (1 − ρ) · V_k(t) + ρ · (e_k(t) − ē_k(t))²`

Directional gradient conflict:

`ℰ_k = 1 − (‖∑_{g ∈ H_k} g‖₂ / ∑_{g ∈ H_k} ‖g‖₂)`

**(17) Fission displacement**

When `V_k > τ_split` or `ℰ_k > τ_grad`, and `m_k > 1`:

- `m_k1 = ⌊m_k / 2⌋`, `m_k2 = m_k − m_k1` (or restore children from `C_k`)
- `p_k1 = p_k + δ · û`, `p_k2 = p_k − δ · û` (`δ > ε_merge` plus post-fission merge cooldown)

**(18) Global Lyapunov-like potential energy**

`U(t) = ∑_{(i,j) ∈ E(t)} [ ½ · α · |w_ij| · d_ij² + γ_wire · d_ij ] + ∑_{i < j} [ β / (d_ij + ε) ]`

## Table III — Falsifiable Three-Way Experimental Matrix

Comparison methods: Fixed MLP, Dynamic Sparse, and MNM.

| Area | Measurement | Fixed MLP / Dynamic Sparse baseline expectations | Falsifiable MNM hypothesis |
|---|---|---|---|
| Continual Learning | Backward transfer and T₁ accuracy retention across T₁ → T₂ → T₃ | MLP suffers severe forgetting; Dynamic Sparse lacks inertial mass protection. | High-mass macro-nodes plus fission retain significantly higher T₁ accuracy than both baselines. |
| Graph Compression | Active node count `N(t)` and MACs versus task accuracy | MLP has fixed `N`; Dynamic Sparse prunes edges but keeps `N` fixed. | Coalescence reduces active traversal nodes `N(t)` while matching baseline fidelity. |
| Interpretability | Cluster purity (NMI) and semantic alignment of constituent sets `C_k` | Distributed hidden units lack explicit hierarchy. | Compound merging yields high-mass nodes whose `C_k` trees map to coherent concepts. |
| Computational Efficiency | Wall-clock runtime, FLOPs, and peak memory footprint | MLP maximizes dense GPU throughput; Dynamic Sparse incurs sparse indexing cost. | Distance-gated propagation and node compression offset spatial update overhead at scale. |
| Structural Stability | Merge/split oscillation rate and energy variance `Var(U(t))` | Static MLP has zero structural dynamics; Dynamic Sparse tracks edge turnover. | Repulsion `β` plus hysteresis `δ > ε_merge` converge to low-oscillation equilibria. |

## Implementation clarifications

The repository audit in [AUDIT_REPORT.md](../AUDIT_REPORT.md) supplies the equation-by-equation as-built crosswalk and limitations. The implementation clarifications below are not claims of literal equivalence to every supplied equation; read the crosswalk before interpreting benchmark outputs.

The equations above remain the authoritative specification. The runnable implementation makes these explicit numerical choices:

- The graph embedding dimension is any positive integer. The browser receives a deterministic two-dimensional PCA projection in `display_position`; the original embedding remains in `position`.
- Propagation sums signed edge signals before applying the mass-dependent threshold and sigmoid. Edge learning uses the Hebbian term and distance-scaled signed decay from (11), then clamps weights to `[-1.5, 1.5]` and applies `τ_prune`.
- Compound merges sum, rather than average, weights in shared directed neighborhoods, as required by (15). Archives retain child node state and all incident edges. A split allocates post-merge edge, readout, error, and gradient changes by child mass fraction and enforces the recorded 32-tick merge cooldown in addition to `δ > ε_merge`.
- The runtime `U(t)` is an instantaneous force-consistent antiderivative of the implemented activation-dependent attraction in (7) and softened repulsion in (8):

  `U_force = Σ_(i,j) α a_i a_j max(0,w_ij) [d_ij − ε ln(1+d_ij/ε)] − Σ_(i<j) β [ln(1+d_ij/ε) + ε/(d_ij+ε) − 1]`.

  It differs from the supplied equation (18), whose terms are not the antiderivative of those force equations. This diagnostic holds activations and weights fixed when differentiating; Hebbian updates, pruning, merging, and fission can change it in either direction. It is Lyapunov-like telemetry, not a convergence proof.

- Phase 4 uses the packaged `scikit-learn` `load_digits` dataset for classes 0–5 in three sequential two-class tasks. The package includes the data, so loading it does not make an external network request. Only the current task's training partition is held by the trainer; held-out test partitions are kept for evaluation.

## Spec Deviations & Limitations

The source equations are retained as supplied. The implementation is a discrete prototype: explicit-Euler position steps, one synchronous sigmoid sweep, clamped immobile input nodes, fixed numerical softening, and fixed weight clipping are not stated in the equations. Equation (18) is not the runtime energy; `MNMGraph.potential_energy()` reports the documented force-consistent antiderivative for fixed activations and weights, and does not establish convergence. Coalesced nodes inherit archived children, but fission restores the original child masses rather than applying the optional floor-half mass split, and the configured split displacement is divided symmetrically between children. Phase 1–3 comparison integrity limits, unimplemented clustering baselines, and the absence of an equal-budget validation sweep are detailed in the audit report.
