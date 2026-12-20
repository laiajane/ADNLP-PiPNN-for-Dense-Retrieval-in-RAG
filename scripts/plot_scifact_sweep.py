"""Render the SciFact validation latency/ANN-recall figure for the report."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=Path("results/search_sweep/scifact-validation-c24d4a0dd7bf4071a019f2e78ad4f2b0"))
    parser.add_argument("--output-dir", type=Path, default=Path("report/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
    methods = [("PiPNN", "#b85b19", "PiPNN (GPU)"), ("HNSW", "#236a9a", "HNSW (CPU)")]
    for ax, model in zip(axes, ["e5", "bge"]):
        with (args.sweep_dir / model / "sweep.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for method, color, label in methods:
            points = sorted([row for row in rows if row["method"] == method], key=lambda row: int(row["effort"]))
            x = [float(row["mean_latency_ms"]) for row in points]
            y = [float(row["ann_recall"]) for row in points]
            ax.plot(x, y, "o-", color=color, markersize=3.5, linewidth=1.3, label=label)
            point = next(row for row in points if int(row["effort"]) == 32)
            ax.scatter([float(point["mean_latency_ms"])], [float(point["ann_recall"])], s=45, facecolors="none", edgecolors=color, linewidths=1.2)
        ax.axhline(.95, color="#777777", linestyle="--", linewidth=.8, zorder=0)
        ax.set_xscale("log")
        ax.set_xlabel("Single-query latency (ms, log scale)")
        ax.set_title(model.upper(), fontsize=10)
        ax.set_ylim(.9, 1.006)
        ax.set_xlim(.045, 220)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("ANN recall@10")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.52, 1.02))
    fig.subplots_adjust(top=.80, bottom=.22, left=.10, right=.99, wspace=.10)
    fig.savefig(args.output_dir / "scifact_validation_tradeoff.pdf", bbox_inches="tight")
    fig.savefig(args.output_dir / "scifact_validation_tradeoff.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
