"""Run the synthetic MNM phases across seeds and generate audit-friendly artifacts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time
from importlib.metadata import PackageNotFoundError, version

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from _common import mean_std, seed_everything, seed_values
from phase1_clustering import run as run_phase1
from phase2_continual import run as run_phase2
from phase3_ablation import run as run_phase3


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#10141c",
        "axes.facecolor": "#151b26",
        "axes.edgecolor": "#536174",
        "axes.labelcolor": "#d8e1ee",
        "text.color": "#e9f0f8",
        "xtick.color": "#bac6d6",
        "ytick.color": "#bac6d6",
        "grid.color": "#536174",
        "font.size": 10,
        "axes.titleweight": "bold",
        "savefig.facecolor": "#10141c",
    })


def _curve_summary(runs: list[dict[str, object]]) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    source = [run["records"] for run in runs]
    means: list[dict[str, float]] = []
    stds: list[dict[str, float]] = []
    for record_index in range(len(source[0])):
        keys = source[0][record_index].keys()
        mean_row: dict[str, float] = {}
        std_row: dict[str, float] = {}
        for key in keys:
            values = [float(records[record_index][key]) for records in source]
            mean_row[key], std_row[key] = mean_std(values)
        means.append(mean_row)
        stds.append(std_row)
    return means, stds


def _aggregate_phase1(runs: list[dict[str, object]], seeds: list[int]) -> dict[str, object]:
    records, records_std = _curve_summary(runs)
    event_values = [
        [float(row["merges"]) + float(row["splits"]) for row in run["records"]]
        for run in runs
    ]
    event_std = [
        mean_std([values[index] for values in event_values])[1]
        for index in range(len(event_values[0]))
    ]
    return {
        "initial_nodes": runs[0]["initial_nodes"],
        "ticks": runs[0]["ticks"],
        "records": records,
        "records_std": records_std,
        "structural_events_std": event_std,
        "snapshot": runs[0]["snapshot"],
        "snapshot_seed": seeds[0],
        "seed_runs": [
            {"seed": seed, "initial_nodes": run["initial_nodes"], "ticks": run["ticks"], "records": run["records"]}
            for seed, run in zip(seeds, runs, strict=True)
        ],
    }


def _aggregate_phase2(runs: list[dict[str, object]], seeds: list[int]) -> dict[str, object]:
    names = list(runs[0]["summary"])
    metric_keys = list(runs[0]["summary"][names[0]])
    summary: dict[str, dict[str, float]] = {}
    summary_std: dict[str, dict[str, float]] = {}
    retention_mean: dict[str, list[list[float]]] = {}
    retention_std: dict[str, list[list[float]]] = {}
    for name in names:
        summary[name] = {}
        summary_std[name] = {}
        for key in metric_keys:
            values = [float(run["summary"][name][key]) for run in runs]
            summary[name][key], summary_std[name][key] = mean_std(values)
        matrices = [run["retention_by_task"][name] for run in runs]
        retention_mean[name], retention_std[name] = [], []
        for row_index in range(3):
            mean_row, std_row = [], []
            for column_index in range(row_index + 1):
                values = [float(matrix[row_index][column_index]) for matrix in matrices]
                average, deviation = mean_std(values)
                mean_row.append(average)
                std_row.append(deviation)
            retention_mean[name].append(mean_row)
            retention_std[name].append(std_row)
    costs: dict[str, dict[str, float]] = {}
    for name, cost in runs[0]["baseline_costs"].items():
        costs[name] = {}
        for key in cost:
            values = [float(run["baseline_costs"][name][key]) for run in runs]
            costs[name][key], costs[name][f"{key}_std"] = mean_std(values)
    mnm_nodes, mnm_nodes_std = mean_std([float(run["mnm_nodes"]) for run in runs])
    return {
        "summary": summary,
        "summary_std": summary_std,
        "retention_by_task_mean": retention_mean,
        "retention_by_task_std": retention_std,
        "baseline_costs": costs,
        "mnm_nodes_mean": mnm_nodes,
        "mnm_nodes_std": mnm_nodes_std,
        "epochs_per_task": runs[0]["epochs_per_task"],
        "samples_per_task": runs[0]["samples_per_task"],
        "seed_runs": [
            {"seed": seed, "summary": run["summary"], "baseline_costs": run["baseline_costs"],
             "mnm_nodes": run["mnm_nodes"]}
            for seed, run in zip(seeds, runs, strict=True)
        ],
    }


def _aggregate_phase3(runs: list[dict[str, object]], seeds: list[int]) -> dict[str, object]:
    names = list(runs[0]["variants"])
    metric_keys = list(runs[0]["variants"][names[0]])
    means: dict[str, dict[str, float]] = {}
    stds: dict[str, dict[str, float]] = {}
    for name in names:
        means[name], stds[name] = {}, {}
        for key in metric_keys:
            values = [float(run["variants"][name][key]) for run in runs]
            means[name][key], stds[name][key] = mean_std(values)
    return {
        "variants": means,
        "variants_std": stds,
        "ticks_per_task": runs[0]["ticks_per_task"],
        "samples_per_task": runs[0]["samples_per_task"],
        "seed_runs": [
            {"seed": seed, "variants": run["variants"]}
            for seed, run in zip(seeds, runs, strict=True)
        ],
    }


def _save_compression(phase1: dict[str, object], seed_count: int) -> None:
    records, deviations = phase1["records"], phase1["records_std"]
    ticks = np.asarray([row["tick"] for row in records])
    nodes = np.asarray([row["active_nodes"] for row in records])
    nodes_sd = np.asarray([row["active_nodes"] for row in deviations])
    nmi = np.asarray([row["nmi"] for row in records])
    nmi_sd = np.asarray([row["nmi"] for row in deviations])
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(ticks, nodes, color=GREEN, linewidth=2, label=f"Active nodes (mean, n={seed_count})")
    ax.fill_between(ticks, nodes - nodes_sd, nodes + nodes_sd, color=GREEN, alpha=0.18, label="±1 sample SD")
    ax.set_xlabel("Simulation tick")
    ax.set_ylabel("Active nodes (count)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.35)
    twin = ax.twinx()
    twin.plot(ticks, nmi, color=ORANGE, linewidth=2, label="Cluster NMI (mean)")
    twin.fill_between(ticks, np.maximum(0, nmi - nmi_sd), np.minimum(1, nmi + nmi_sd), color=ORANGE, alpha=0.16)
    twin.set_ylabel("Normalized mutual information (0–1)")
    twin.set_ylim(0, 1.05)
    ax.set_title(f"Phase 1 · synthetic clusters · N₀={phase1['initial_nodes']}, {phase1['ticks']} ticks, {seed_count} seeds")
    handles, labels = ax.get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    ax.legend(handles + twin_handles, labels + twin_labels, loc="best", frameon=False)
    fig.text(0.5, 0.015, "Prototype synthetic task; lines show seed means and bands show sample standard deviation.", ha="center", fontsize=8, color="#bac6d6")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "compression_curve.png")


def _save_energy(phase1: dict[str, object], seed_count: int) -> None:
    records, deviations = phase1["records"], phase1["records_std"]
    ticks = np.asarray([row["tick"] for row in records])
    energy = np.asarray([row["energy"] for row in records])
    energy_sd = np.asarray([row["energy"] for row in deviations])
    events = np.asarray([row["merges"] + row["splits"] for row in records])
    event_sd = np.asarray(phase1["structural_events_std"])
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(ticks, energy, color=BLUE, linewidth=2, label=f"U(t), mean (n={seed_count})")
    ax.fill_between(ticks, energy - energy_sd, energy + energy_sd, color=BLUE, alpha=0.18, label="±1 sample SD")
    ax.set_xlabel("Simulation tick")
    ax.set_ylabel("Lyapunov-like diagnostic U (model units)")
    ax.grid(alpha=0.35)
    twin = ax.twinx()
    twin.step(ticks, events, where="post", color=VERMILLION, linewidth=1.8, label="Cumulative merge + split events")
    twin.fill_between(ticks, np.maximum(0, events - event_sd), events + event_sd, step="post", color=VERMILLION, alpha=0.12)
    twin.set_ylabel("Cumulative structural events (count)")
    ax.set_title(f"Phase 1 · energy and structural events · {seed_count} seeds")
    handles, labels = ax.get_legend_handles_labels()
    twin_handles, twin_labels = twin.get_legend_handles_labels()
    ax.legend(handles + twin_handles, labels + twin_labels, loc="best", frameon=False)
    fig.text(
        0.5, 0.015,
        f"Synthetic task; N₀={phase1['initial_nodes']}, {phase1['ticks']} ticks, {seed_count} seeds. "
        "U(t) is Lyapunov-like telemetry, not a convergence proof.",
        ha="center", fontsize=8, color="#bac6d6",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "energy_stability.png")


def _save_continual(phase2: dict[str, object], seed_count: int) -> None:
    summary, deviations = phase2["summary"], phase2["summary_std"]
    names = list(summary)
    x = np.arange(len(names))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    for offset, key, label, color in (
        (-width, "t1_after_t1", "After T₁", GREEN),
        (0, "t1_after_t2", "After T₂", BLUE),
        (width, "t1_after_t3", "After T₃", ORANGE),
    ):
        means = [summary[name][key] for name in names]
        errors = [deviations[name][key] for name in names]
        ax.bar(x + offset, means, width, yerr=errors, capsize=3, label=f"{label} (mean ± SD)", color=color)
    ax.set_xticks(x, names, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Classifier")
    ax.set_ylabel("T₁ test accuracy (fraction)")
    ax.set_title(f"Phase 2 · synthetic distribution shifts · {phase2['samples_per_task']} examples/task, {phase2['epochs_per_task']} epochs, {seed_count} seeds")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(frameon=False, ncol=3)
    fig.text(0.5, 0.015, "Three sequential tasks share labels 0–2; MNM is a prototype-memory comparison, not a matched neural architecture.", ha="center", fontsize=8, color="#bac6d6")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, "continual_retention.png")


def _save_ablation(phase3: dict[str, object], seed_count: int) -> None:
    variants, deviations = phase3["variants"], phase3["variants_std"]
    names = list(variants)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = (
        ("accuracy", "Final task accuracy (fraction)", BLUE),
        ("active_edges", "Active edges (count)", GREEN),
        ("oscillation_rate", "Merge/split events per tick (rate)", VERMILLION),
        ("forgetting", "T₁ forgetting (fraction; positive = loss)", ORANGE),
    )
    for axis, (key, title, color) in zip(axes.flat, panels, strict=True):
        values = [variants[name][key] for name in names]
        errors = [deviations[name][key] for name in names]
        axis.bar(np.arange(len(names)), values, yerr=errors, capsize=3, color=color, alpha=0.9)
        axis.set_xticks(np.arange(len(names)), names, rotation=22, ha="right")
        axis.set_title(title)
        axis.set_xlabel("Ablation variant")
        axis.set_ylabel(title)
        axis.grid(axis="y", alpha=0.3)
        axis.legend(handles=[Patch(facecolor=color, label="Seed mean; error bars ±1 sample SD")], frameon=False, fontsize=8)
    fig.suptitle(f"Phase 3 · synthetic stress test · {phase3['samples_per_task']} examples/task, {phase3['ticks_per_task']} ticks/task, {seed_count} seeds", fontweight="bold")
    fig.text(0.5, 0.015, "Error bars show sample SD across seeds; alternating error observations deliberately stress fission.", ha="center", fontsize=8, color="#bac6d6")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    _save(fig, "ablation_summary.png")


def _save(fig: plt.Figure, filename: str) -> None:
    fig.savefig(RESULTS / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _pm(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def _summary_markdown(metrics: dict[str, object]) -> str:
    phase1 = metrics["phase1"]
    final = phase1["records"][-1]
    final_sd = phase1["records_std"][-1]
    phase2, phase3 = metrics["phase2"], metrics["phase3"]
    lines = [
        "# MNM Benchmark Summary",
        "",
        f"Prototype results on synthetic tasks; {metrics['metadata']['seed_count']} seeds "
        f"({metrics['metadata']['seeds']}), reported as mean ± sample SD.",
        "These results are not evidence of general performance or superiority.",
        "",
        "## Table III — Prototype observations",
        "",
        "| Phase / system | Accuracy / NMI | Retention / forgetting | Structural metrics |",
        "|---|---:|---:|---:|",
        f"| Phase 1 synthetic clustering | NMI {_pm(final['nmi'], final_sd['nmi'])} | "
        f"compression {_pm(final['compression_ratio'], final_sd['compression_ratio'])} | "
        f"{_pm(final['active_nodes'], final_sd['active_nodes'])} nodes, "
        f"{_pm(final['active_edges'], final_sd['active_edges'])} edges |",
    ]
    for name, row in phase2["summary"].items():
        std = phase2["summary_std"][name]
        lines.append(
            f"| Phase 2 {name} | T₃ accuracy {_pm(row['t3_accuracy_after_t3'], std['t3_accuracy_after_t3'])} | "
            f"T₁ after T₃ {_pm(row['t1_after_t3'], std['t1_after_t3'])}; "
            f"BWT {_pm(row['backward_transfer'], std['backward_transfer'])} | "
            f"forgetting {_pm(row['forgetting'], std['forgetting'])} |"
        )
    for name, row in phase3["variants"].items():
        std = phase3["variants_std"][name]
        lines.append(
            f"| Phase 3 {name} | accuracy {_pm(row['accuracy'], std['accuracy'])} | "
            f"forgetting {_pm(row['forgetting'], std['forgetting'])} | "
            f"{_pm(row['active_nodes'], std['active_nodes'])} nodes; "
            f"{_pm(row['active_edges'], std['active_edges'])} edges |"
        )
    lines += [
        "",
        "### Baseline accounting",
        "",
        "Fixed MLP and Dynamic Sparse are matched to each other in layer shape, active weights, active parameters, and MACs. "
        "MNM is **not** parameter- or MAC-matched: its Phase 2 classifier is a growing labeled-prototype graph. "
        "Do not interpret this as a fair three-way efficiency comparison.",
        "",
        "| Baseline | Active parameters (mean ± SD) | MACs/sample (mean ± SD) |",
        "|---|---:|---:|",
    ]
    for name, cost in phase2["baseline_costs"].items():
        lines.append(
            f"| {name} | {_pm(cost['active_parameters'], cost['active_parameters_std'])} | "
            f"{_pm(cost['macs_per_sample'], cost['macs_per_sample_std'])} |"
        )
    lines += [
        "",
        "The Phase 3 fission error stream is intentionally alternating and is a structural stress test, not a learned-error evaluation.",
        "See `AUDIT_REPORT.md` for deviations, scope limits, and verification commands.",
        "",
    ]
    return "\n".join(lines)


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("numpy", "scipy", "matplotlib", "pytest", "scikit-learn"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def run(seed: int = 7, quick: bool = False, seeds: int = 5) -> dict[str, object]:
    seed_list = seed_values(seed, seeds)
    RESULTS.mkdir(parents=True, exist_ok=True)
    _style()
    started = time.perf_counter()
    phase1_runs, phase2_runs, phase3_runs = [], [], []
    for run_seed in seed_list:
        seed_everything(run_seed)
        phase1_runs.append(run_phase1(seed=run_seed, quick=quick))
        phase2_runs.append(run_phase2(seed=run_seed, quick=quick))
        phase3_runs.append(run_phase3(seed=run_seed, quick=quick))
    phase1 = _aggregate_phase1(phase1_runs, seed_list)
    phase2 = _aggregate_phase2(phase2_runs, seed_list)
    phase3 = _aggregate_phase3(phase3_runs, seed_list)
    metadata: dict[str, object] = {
        "project": "The Metis Neural Model",
        "seed": seed,
        "seeds": seed_list,
        "seed_count": len(seed_list),
        "mode": "quick" if quick else "full",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or "unspecified CPU",
        "logical_cpu_count": os.cpu_count(),
        "dependencies": _package_versions(),
        "network_access": False,
        "device": "CPU",
    }
    metrics: dict[str, object] = {
        "metadata": metadata,
        "phase1": phase1,
        "phase2": phase2,
        "phase3": phase3,
    }
    _save_compression(phase1, len(seed_list))
    _save_energy(phase1, len(seed_list))
    _save_continual(phase2, len(seed_list))
    _save_ablation(phase3, len(seed_list))
    metadata["runtime_seconds"] = time.perf_counter() - started
    snapshot = phase1["snapshot"]
    snapshot["run_metadata"] = {
        "seed": seed_list[0],
        "seed_count": len(seed_list),
        "aggregate_seeds": seed_list,
        "snapshot_is_first_seed_representative": True,
    }
    (RESULTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (RESULTS / "demo_snapshot.json").write_text(
        json.dumps(snapshot, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (RESULTS / "summary_table.md").write_text(_summary_markdown(metrics), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use smaller datasets and fewer ticks")
    parser.add_argument("--seed", type=int, default=7, help="First seed in the consecutive seed range")
    parser.add_argument("--seeds", type=int, default=5, help="Number of consecutive seeds to run (minimum 3)")
    args = parser.parse_args()
    try:
        output = run(seed=args.seed, quick=args.quick, seeds=args.seeds)
    except ValueError as error:
        parser.error(str(error))
    phase1_last = output["phase1"]["records"][-1]
    phase1_sd = output["phase1"]["records_std"][-1]
    print(f"Completed {output['metadata']['mode']} benchmark (seeds={output['metadata']['seeds']}).")
    print(
        f"Phase 1: active nodes={_pm(phase1_last['active_nodes'], phase1_sd['active_nodes'])}, "
        f"compression={_pm(phase1_last['compression_ratio'], phase1_sd['compression_ratio'])}, "
        f"NMI={_pm(phase1_last['nmi'], phase1_sd['nmi'])}"
    )
    for name, row in output["phase2"]["summary"].items():
        std = output["phase2"]["summary_std"][name]
        print(
            f"Phase 2 {name}: T1 after T3={_pm(row['t1_after_t3'], std['t1_after_t3'])}, "
            f"T3 accuracy={_pm(row['t3_accuracy_after_t3'], std['t3_accuracy_after_t3'])}"
        )
    print(f"Runtime: {output['metadata']['runtime_seconds']:.2f} seconds (CPU).")
    print(f"Artifacts: {RESULTS}")


if __name__ == "__main__":
    main()
