# The Metis Neural Model (MNM)

MNM is a local, CPU-friendly experiment in learning with a spatial dynamic graph. Nodes carry position, activation, structural mass and non-destructive constituent pointers. Sparse directed connections propagate distance-modulated signals; activity can grow connections, mass changes inertia, and persistent compatible concepts can coalesce or fission.

This repository is an experimental benchmark, not evidence that MNM outperforms established methods. Results depend on the included synthetic tasks. The energy is a Lyapunov-like diagnostic, not a proof of convergence. The browser visualizer is an illustrative JavaScript simulation, independent of the Python benchmark runtime.

## Equations (1)–(18)

Notation: \(p_i\) is node position, \(m_i\) its mass, \(a_i\) its activation, \(c_{ij}\) directed connectivity, \(w_{ij}\) its weight, \(d_{ij}=\|p_i-p_j\|_2\), and \(\lambda\) the distance scale.

1. \(d_{ij}=\|p_i-p_j\|_2\)
2. \(\phi(d_{ij})=\exp(-d_{ij}/\lambda)\)
3. \(s_{ij}=c_{ij}a_iw_{ij}\phi(d_{ij})\)
4. \(\theta_j(m_j)=\theta_0+\kappa\log(1+\max(0,m_j-1))\)
5. \(a_j(t+1)=\operatorname{clip}_{[0,1]}(\rho a_j(t)+(1-\rho)\max(x_j(t),\sum_i s_{ij}))\)
6. \(c_{ij}\in\{0,1\},\quad E=\{(i,j):c_{ij}=1\}\)
7. \(c_{ij}\leftarrow1\quad\text{if }d_{ij}<R_{\rm grow}\land a_i a_j>\tau_{\rm grow}\)
8. \(\dot w_{ij}=-\eta(1+d_{ij}/\lambda)w_{ij}\)
9. \(F^{\rm rep}_{ij}=-\mu(p_j-p_i)/(d_{ij}(d_{ij}+\xi)^2)\), with numerical softening \(\xi=0.08\)
10. \(F^{\rm att}_{ij}=\alpha w_{ij}\phi(d_{ij})(p_j-p_i)\)
11. \(\dot p_i=(F_i^{\rm rep}+F_i^{\rm att})/m_i\)
12. \(U=\frac12\sum_{(i,j)\in E}|w_{ij}|d_{ij}^2+\mu\sum_{i<j}1/(d_{ij}+\xi)\)
13. \(\bar a_{ij}(t)=\beta\bar a_{ij}(t-1)+(1-\beta)a_i(t)a_j(t)\)
14. \(\operatorname{sim}(i,j)=\frac{w_i^\top w_j}{\|w_i\|_2\|w_j\|_2}\) on the shared outgoing-target basis
15. \(i,j\mapsto k\quad\text{only if }d_{ij}<\epsilon_{\rm merge}\land\bar a_{ij}>\tau_{\rm persist}\land\operatorname{sim}(i,j)>\tau_{\rm sim}\)
16. \(m_k=m_i+m_j,\quad C_k=\{i,j\}\) (the children are retained as inactive records)
17. \(p_k=(m_ip_i+m_jp_j)/(m_i+m_j)\)
18. \(V_k>\tau_{\rm split}\lor\mathcal E_k>\tau_{\rm grad},\ m_k>1\Rightarrow k\mapsto(i,j),\quad\mathcal E_k=1-\|\sum g\|_2/\sum\|g\|_2,\quad\|p_i-p_j\|=\delta>\epsilon_{\rm merge}\)

In the implementation, the signal is passed through a hard mass-dependent threshold, positions use a discrete Euler step, and \(U\) is reported as a diagnostic. These practical details make no guarantee that \(U(t)\) decreases monotonically.

## Install and run

Requires Python 3.11 or newer. No network, GPU, credentials, or paid service is used at runtime.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
pytest
python experiments\run_all.py --quick
python experiments\run_all.py
```

`--quick` uses fewer nodes, examples and ticks for a short smoke run. The full run uses the Phase 1 default of 250 initial nodes. Pass `--seed 123` (or another integer) to reproduce a run with a different seed. The runner writes `results/metrics.json`, `results/summary_table.md`, `results/demo_snapshot.json`, and four PNG figures.

## Live visualizer

Run `python experiments\run_all.py --quick` first to generate the example snapshot. Open [visualizer.html](visualizer.html) directly in a browser, then use **Load snapshot** to select `results/demo_snapshot.json`. No local server is required. **Reset** starts a fresh JavaScript demo; **Play / Pause / Step** operate the simulation, and **Fire Concept Pulse** stimulates nearby nodes. Click any node to inspect its constituent pointers.

## Experimental phases

- **Phase 1 — Symbolic Clustering & Graph Compression:** spatial synthetic concept clusters, node compression, active-edge count, NMI and potential energy.
- **Phase 2 — Continual Learning Without Replay:** sequential three-task classification, with no retained raw-example replay buffers. The MLP and SET-style baselines use the same layer dimensions and fixed sparse-mask budget, so active parameter counts and per-sample MACs match; the MNM readout retains class-level graph prototypes.
- **Phase 3 — Mechanism Ablations:** full MNM compared with disabled distance decay, disabled compound coalescence, and disabled fission. Reports final task accuracy, active edges, structural event rate, and T₁ forgetting.

The result table is generated from actual run metrics. Prototype-node count is structural memory, not a direct parameter-count equivalent to the MLPs; interpret the cross-model comparison accordingly.
