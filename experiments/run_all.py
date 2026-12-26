"""Run all MNM experimental phases and generate presentation artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase1_clustering import run as run_phase1
from phase2_continual import run as run_phase2
from phase3_ablation import run as run_phase3


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#10141c",
        "axes.facecolor": "#151b26",
        "axes.edgecolor": "#536174",
        "axes.labelcolor": "#d8e1ee",
        "text.color": "#e9f0f8",
        "xtick.color": "#bac6d6",
        "ytick.color": "#bac6d6",
        "grid.color": "#334155",
        "font.size": 10,
        "axes.titleweight": "bold",
        "savefig.facecolor": "#10141c",
    })


def _save_compression(phase1: dict[str, object]) -> None:
    records = phase1["records"]
    ticks = [row["tick"] for row in records]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    ax.plot(ticks, [row["active_nodes"] for row in records], color="#53d6b2", linewidth=2.5, label="Active nodes")
    ax.set_xlabel("Simulation tick")
    ax.set_ylabel("Active nodes")
    ax.grid(alpha=0.35)
    twin = ax.twinx()
    twin.plot(ticks, [row["nmi"] for row in records], color="#ffbd69", linewidth=2, label="Cluster NMI")
    twin.set_ylabel("Normalized mutual information")
    twin.set_ylim(0, 1.05)
    ax.set_title("Phase 1 — graph compression and cluster quality")
    _save(fig, "compression_curve.png")


def _save_energy(phase1: dict[str, object]) -> None:
    records = phase1["records"]
    ticks = [row["tick"] for row in records]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    ax.plot(ticks, [row["energy"] for row in records], color="#84a9ff", linewidth=2.4, label="Potential energy")
    ax.set_xlabel("Simulation tick")
    ax.set_ylabel("U(t)")
    ax.grid(alpha=0.35)
    events = [row["merges"] + row["splits"] for row in records]
    twin = ax.twinx()
    twin.step(ticks, events, where="post", color="#ff758f", linewidth=2, label="Cumulative merge/split events")
    twin.set_ylabel("Cumulative structural events")
    ax.set_title("Phase 1 — energy and structural events")
    _save(fig, "energy_stability.png")


def _save_continual(phase2: dict[str, object]) -> None:
    summary = phase2["summary"]
    names = list(summary)
    x = np.arange(len(names))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.2, 4.9), constrained_layout=True)
    for offset, key, label, color in (
        (-width, "t1_after_t1", "After T₁", "#53d6b2"),
        (0, "t1_after_t2", "After T₂", "#84a9ff"),
        (width, "t1_after_t3", "After T₃", "#ffbd69"),
    ):
        ax.bar(x + offset, [summary[name][key] for name in names], width, label=label, color=color)
    ax.set_xticks(x, names, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("T₁ test accuracy")
    ax.set_title("Phase 2 — retention of the first task")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(frameon=False, ncol=3)
    _save(fig, "continual_retention.png")


def _save_ablation(phase3: dict[str, object]) -> None:
    variants = phase3["variants"]
    names = list(variants)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    panels = (
        ("accuracy", "Final task accuracy", "#53d6b2"),
        ("active_edges", "Active edges", "#84a9ff"),
        ("oscillation_rate", "Merge/split events per tick", "#ff758f"),
        ("forgetting", "T₁ forgetting (positive = loss)", "#ffbd69"),
    )
    for axis, (key, title, color) in zip(axes.flat, panels):
        values = [variants[name][key] for name in names]
        axis.bar(np.arange(len(names)), values, color=color, alpha=0.9)
        axis.set_xticks(np.arange(len(names)), names, rotation=22, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
    fig.suptitle("Phase 3 — mechanism ablations", fontweight="bold")
    _save(fig, "ablation_summary.png")


def _save(fig: plt.Figure, filename: str) -> None:
    fig.savefig(RESULTS / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _summary_markdown(metrics: dict[str, object]) -> str:
    phase1 = metrics["phase1"]["records"][-1]
    lines = [
        "# MNM Benchmark Summary",
        "",
        "Results are from the recorded local run; values are not claims of general performance.",
        "",
        "## Table III — Experimental results",
        "",
        "| Phase / system | Accuracy / NMI | Retention / forgetting | Structural metrics |",
        "|---|---:|---:|---:|",
        f"| Phase 1 clustering | NMI {phase1['nmi']:.3f} | compression {phase1['compression_ratio']:.3f} | "
        f"{phase1['active_nodes']} nodes, {phase1['active_edges']} edges |",
    ]
    for name, row in metrics["phase2"]["summary"].items():
        lines.append(
            f"| Phase 2 {name} | T₃ accuracy {row['t3_accuracy_after_t3']:.3f} | "
            f"T₁ after T₃ {row['t1_after_t3']:.3f}; BWT {row['backward_transfer']:.3f} | "
            f"forgetting {row['forgetting']:.3f} |"
        )
    for name, row in metrics["phase3"]["variants"].items():
        lines.append(
            f"| Phase 3 {name} | accuracy {row['accuracy']:.3f} | "
            f"forgetting {row['forgetting']:.3f} | {row['active_nodes']} nodes, "
            f"{row['active_edges']} edges, {row['merges']} merges, {row['splits']} splits |"
        )
    costs = metrics["phase2"]["baseline_costs"]
    lines += [
        "",
        "Baseline shape/density matches are recorded as active parameters and per-sample MACs:",
        "",
        "| Baseline | Active parameters | MACs / sample |",
        "|---|---:|---:|",
    ]
    for name, cost in costs.items():
        lines.append(f"| {name} | {cost['active_parameters']} | {cost['macs_per_sample']} |")
    lines.append("")
    return "\n".join(lines)


def run(seed: int = 7, quick: bool = False) -> dict[str, object]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    _style()
    phase1 = run_phase1(seed=seed, quick=quick)
    phase2 = run_phase2(seed=seed, quick=quick)
    phase3 = run_phase3(seed=seed, quick=quick)
    metrics: dict[str, object] = {
        "metadata": {
            "project": "The Metis Neural Model",
            "seed": seed,
            "mode": "quick" if quick else "full",
            "dependencies": ["numpy", "scipy", "matplotlib"],
            "network_access": False,
        },
        "phase1": phase1,
        "phase2": phase2,
        "phase3": phase3,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS / "demo_snapshot.json").write_text(json.dumps(phase1["snapshot"], indent=2), encoding="utf-8")
    (RESULTS / "summary_table.md").write_text(_summary_markdown(metrics), encoding="utf-8")
    _save_compression(phase1)
    _save_energy(phase1)
    _save_continual(phase2)
    _save_ablation(phase3)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use smaller datasets and fewer simulation ticks")
    parser.add_argument("--seed", type=int, default=7, help="Reproducible experiment seed")
    args = parser.parse_args()
    output = run(seed=args.seed, quick=args.quick)
    phase1_last = output["phase1"]["records"][-1]
    print(f"Completed {output['metadata']['mode']} benchmark (seed={args.seed}).")
    print(f"Phase 1: {phase1_last['active_nodes']} active nodes, "
          f"compression={phase1_last['compression_ratio']:.3f}, NMI={phase1_last['nmi']:.3f}")
    for name, row in output["phase2"]["summary"].items():
        print(f"Phase 2 {name}: T1 retention={row['t1_after_t3']:.3f}, "
              f"T3 accuracy={row['t3_accuracy_after_t3']:.3f}")
    print(f"Artifacts: {RESULTS}")
