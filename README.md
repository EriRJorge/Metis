# The Metis Neural Model (MNM)

MNM is a local, CPU-friendly experiment in learning with a spatial dynamic graph. Nodes carry position, activation, structural mass and non-destructive constituent pointers. Sparse directed connections propagate distance-modulated signals; activity can grow connections, mass changes inertia, and persistent compatible concepts can coalesce or fission. See [DESIGN.md](DESIGN.md) for the implementation choices and [docs/MNM_SPEC.md](docs/MNM_SPEC.md) for equations (1)–(18) and Table III.

This repository is an experimental prototype, not evidence that MNM outperforms established methods. Phases 1–3 use synthetic tasks; Phase 4 uses the packaged handwritten-digits dataset, with no runtime network calls. Results are prototype observations and must not be read as evidence of generalization or superiority. The force-consistent energy is a Lyapunov-like diagnostic, not a proof of convergence. Static Snapshot Mode is read-only; live execution is performed by the local Python process.

## Equations (1)–(18)

The authoritative equations are reproduced in [docs/MNM_SPEC.md](docs/MNM_SPEC.md). Core dynamics are:

1. Fixed layers: \(h^{(l+1)}=\sigma(W^{(l)}h^{(l)}+b^{(l)})\).
2. Graph state: \(G(t)=(V(t),E(t),P(t),W(t),M(t))\); node \(i\) has position \(p_i\), mass \(m_i\), activation \(a_i\), and constituent set \(C_i\).
3. \(d_{ij}=\|p_i-p_j\|_2,\quad\phi(d)=e^{-d/\lambda}\).
4. \(S_{i\to j}=c_{ij}w_{ij}a_i\phi(d_{ij}),\quad z_j=\sum_iS_{i\to j}-\theta_j(m_j),\quad a_j=\sigma(z_j)\).
5. \(F_{\mathrm{att},ij}=\alpha a_i a_j\max(0,w_{ij})(p_j-p_i)/(d_{ij}+\epsilon)\).
6. \(F_{\mathrm{rep},ij}=-\beta(p_j-p_i)/(d_{ij}+\epsilon)^2,\quad \dot p_i=(\eta/m_i)\sum_j(F_{\mathrm{att},ij}+F_{\mathrm{rep},ij})\).
7. Grow an edge only when \(d_{ij}<R_{\mathrm{grow}}\) and \(a_i a_j>\tau_{\mathrm{grow}}\); update weights by distance-scaled metabolic decay plus Hebbian co-activation.
8. Merge only when proximity, persistent co-activation, and output-weight cosine similarity all pass. Preserve child pointers, sum mass and shared directed weights, and use the center of mass for the macro position.
9. Split when running error variance or decayed gradient-direction conflict exceeds its threshold; apply \(\delta>\epsilon_{\mathrm{merge}}\) and the post-fission cooldown.
10. Monitor the specified \(U(t)\) in equation (18). The runtime reports a force-consistent potential documented in the spec's implementation clarifications; either form is Lyapunov-like telemetry, not a convergence proof.

## Install and run

Requires Python 3.11 or newer. No network, GPU, credentials, or paid service is used at runtime.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python experiments\run_all.py --quick --seeds 3
python experiments\run_all.py
```

The exact dependency versions are pinned in `requirements.txt`. `--quick` uses fewer nodes, examples and ticks; both modes run at least three seeds. The default full benchmark uses five consecutive seeds beginning at 7 and 250 initial Phase 1 nodes. For example, `--seed 123 --seeds 3` uses seeds 123–125. The runner writes raw per-seed metrics, mean ± sample standard deviation, environment/runtime metadata, `results/summary_table.md`, a first-seed representative snapshot, and four PNG figures.

## Reproducibility

All experiment CLIs accept `--seed` and `--seeds`; Python's `random`, NumPy's legacy RNG, and each explicitly constructed `numpy.random.default_rng` stream are initialized from the run seed (derived streams are documented in code). The default is five consecutive seeds; fewer than three are rejected. Seeds and package/platform metadata are stored in `results/metrics.json`. The PNGs plot seed means with sample-standard-deviation bands/error bars. The snapshot is representative of the first seed, not an average graph.

Validation hardware for this audit: CPU-only Windows 11 laptop, AMD Ryzen 7 5825U (8 cores / 16 logical CPUs), 13.8 GiB reported physical memory, Python 3.14.2. The full five-seed synthetic benchmark (seeds 7–11) took 881.78 seconds (14 min 42 sec), and the five-seed packaged-digits run took 804.53 seconds (13 min 25 sec) on this machine; runtimes vary by hardware and mode. The digits run showed T₁ accuracy fall from 0.656 ± 0.231 after T₁ to 0.000 ± 0.000 after T₃, with T₃ at 0.499 ± 0.006. Exact observed versions and runtimes are recorded in `results/metrics.json` and `results/phase4_real_data.json`. No GPU is used. Reproduce the reported full synthetic run with `python experiments\run_all.py`; run the separate five-seed packaged-digits study with `python experiments\phase4_real_data.py`.

## Spec Deviations & Limitations

- The graph uses a sigmoid activation and signed summed propagation, but runs a single synchronous explicit-Euler sweep per sample. Positions use a discrete step, inputs are clamped and immobile, mass thresholds use `θ₀ + s·log1p(m−1)`, and edge weights are clipped to `[-1.5, 1.5]`. Growth initializes each newly connected directed edge to `0.1`; the model may then learn/prune it in that same tick.
- The implementation's force-consistent `U(t)` differs from supplied equation (18); it is telemetry, not a proven Lyapunov function. See the equation-by-equation audit in `AUDIT_REPORT.md` and clarifications in `docs/MNM_SPEC.md`.
- The Fixed MLP and Dynamic Sparse baselines are matched to each other in layer shape and active weight budget. **MNM is not parameter/MAC matched**: Phase 2 uses labeled class prototypes, not the same trained classifier/readout workload. Prototype-node counts are not dense parameter counts. No equal-budget hyperparameter sweep or validation-based model selection has been run.
- Phase 2 is a three-task synthetic distribution-shift task: each task reuses labels 0–2 rather than introducing disjoint classes. The MNM branch stores class-center prototypes and does not train the graph as the MLPs are trained.
- Phase 3 stores individual synthetic training examples as graph nodes and feeds deliberately alternating error observations to exercise fission. It is a structural stress test, not an independent learned-error or fair accuracy comparison.
- Phase 1 constructs initial functional signatures and graph edges from synthetic cluster labels. It is not a fully unsupervised comparison; k-means and spectral clustering reference baselines are not implemented.
- Phase 4 is the only current learned MNM classification path. It uses one-pass 8×8 packaged digits for classes 0–5 and no raw training-example replay; its small scale and observed forgetting/structural oscillation preclude a performance claim.

### Limitations & Threats to Validity

The synthetic phases are small, label-informed prototypes/stress tests and cannot establish semantic concept discovery or real-world continual-learning performance. The digits task is a small packaged dataset and does not represent large-scale images or deployment shifts. Sparse edge updates, pairwise force calculations, archive retention, and PCA export add prototype overhead; no controlled wall-clock, peak-memory, energy, or FLOP comparison is reported. Baseline cost matching applies only between the two MLP baselines, not MNM. Seeds and error bars expose variability but do not replace confidence intervals, preregistered validation, statistical hypothesis tests, or independent replication. No formal convergence proof exists for the coupled learning and structural dynamics.

Run Phase 4 separately for a small real-data continual-learning demonstration:

```powershell
python experiments\phase4_real_data.py --quick
python experiments\phase4_real_data.py --seed 7
```

It trains sequentially on digits 0–1, 2–3, and 4–5, with a shared six-class readout and no raw-example replay. It writes `results/phase4_real_data.json` and `results/phase4_demo_snapshot.json`. The included `scikit-learn` digits data are loaded from the installed package; no dataset download is performed. Quick-run scores can be poor and are reported as measured rather than tuned to favor MNM.

## Live visualizer

Open [visualizer.html](visualizer.html) directly and load `results/demo_snapshot.json` / `results/phase4_demo_snapshot.json` with **Load Snapshot**. When served over HTTP, the page attempts to load `results/demo_snapshot.json` automatically. Static Snapshot Mode is read-only. To connect the page to real Python graph execution, run:

```powershell
python server.py --quick
```

Open `http://127.0.0.1:8000/`, select **Use Live Python Backend**, then use **Step**, **Play**, **Reset**, and **Inject Stimulus Pulse**. The local-only server uses Python's built-in HTTP server and exposes `/api/reset`, `/api/step`, `/api/pulse`, and `/api/params`. Browser controls issue requests to Python; there is no JavaScript model simulation.

## Hosted visualizer

The Docker image serves the visualizer page and Python API from one origin, so visitors can use Live Python mode without running anything on their own computers.

Build and try it locally:

~~~sh
docker build -t metis-visualizer .
docker run --rm -p 8080:8080 -e METIS_COOKIE_SECURE=0 metis-visualizer
~~~

Then open http://localhost:8080/. For a VPS or container host, deploy the image with port 8080 and HTTPS enabled at the host or its reverse proxy. Keep METIS_COOKIE_SECURE=1 for HTTPS deployments. The included /healthz endpoint can be used for the host's health check.

Each browser receives a random, HTTP-only session cookie. Live graph state is isolated by visitor and kept in memory for up to four hours; restarting the service clears active sessions. This first deployment is intended to run as one application instance. Multiple replicas need a shared session store before they can safely serve the same visitors. The Docker command uses the quick packaged-digits training subset to keep the live demo responsive.

## Hostinger Git Deployment (Static Snapshot Mode)

Hostinger's standard hPanel Git deployment serves repository files directly and does not run the Python API. The root index.html redirects to visualizer.html, which automatically loads the committed results/demo_snapshot.json. Visitors get read-only snapshot mode; the Docker/Python live server remains available for a future VPS deployment.

In hPanel, open **Advanced > Git** and configure:

- **Repository:** https://github.com/EriRJorge/Metis.git
- **Branch:** master
- **Directory / deployment path:** repository root (.)
- **Target domain:** erirjorge.mnm.com (or mnm.erirjorge.com if using the erirjorge.com domain)

Deploy the branch root so index.html is served at /. The included .htaccess disables directory listings, declares HTML and JSON MIME types, and gives JSON snapshots a short cache lifetime.

## Experimental phases

- **Phase 1 — Symbolic Clustering & Graph Compression:** spatial synthetic concept clusters, node compression, active-edge count, NMI and potential energy.
- **Phase 2 — Synthetic Distribution Shifts:** sequential three-task classification with no prior-task training examples retained. Fixed MLP and Dynamic Sparse budgets match each other; the MNM class-prototype branch is a distinct, non-parameter-matched method.
- **Phase 3 — Mechanism Ablations:** full MNM compared with disabled distance decay, disabled compound coalescence, and disabled fission. Reports final task accuracy, active edges, structural event rate, and T₁ forgetting.
- **Phase 4 — Real-data continual learning:** a separate one-pass experiment on the packaged 8×8 handwritten digits data, partitioned into three disjoint two-class tasks. The readout gradients and cross-entropy errors feed the graph's fission diagnostics. This small run is not directly comparable to Phases 1–3 and does not establish competitive accuracy.

The result table is generated from actual run metrics across seeds. Prototype-node count is structural memory, not a direct parameter-count equivalent to the MLPs; interpret cross-model accuracy accordingly. See [AUDIT_REPORT.md](AUDIT_REPORT.md) for equation fidelity, remaining caveats, and independent verification commands.
