"""Collect the MS MARCO 500K validation sweep and test runs into pandas tables.

Run from the project root:
    python scripts/summarize_msmarco_500k.py
    python scripts/summarize_msmarco_500k.py --test-root results/msmarco_test/232816 \
        --sweep-root results/msmarco_sweep_500k --output-dir results/msmarco_summary_500k
"""
import argparse
import json
from pathlib import Path

import pandas as pd

MODELS = ["e5", "bge"]
METHODS = ["Exact", "PiPNN", "HNSW"]
METRICS = ["ann_recall", "relevance_recall", "ndcg", "build_seconds"]


def order(df):
    """Fixed row order: e5 before bge, Exact/PiPNN/HNSW."""
    df = df.copy()
    df["model"] = pd.Categorical(df["model"], MODELS, ordered=True)
    df["method"] = pd.Categorical(df["method"], METHODS, ordered=True)
    return df


def load_test_runs(root, corpus_size):
    frames = []
    for summary in sorted(root.glob("*-seed-*/msmarco-*/summary.csv")):
        manifest = json.loads((summary.parent / "manifest.json").read_text())
        if manifest["status"] != "completed":
            raise ValueError(f"Incomplete run: {summary.parent}")
        if manifest["corpus_size"] != corpus_size:
            raise ValueError(f"Expected corpus size {corpus_size} in {summary.parent}")
        settings = manifest["arguments"]
        frame = pd.read_csv(summary)
        frame["seed"] = settings["seed"]
        frame["beam_width"] = settings["beam_width"]
        frame["ef"] = settings["ef"]
        frame["gpu"] = manifest["gpu"]
        frame["host"] = manifest["host"]
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No summary.csv files under {root}")
    runs = pd.concat(frames, ignore_index=True)

    seeds = runs.drop_duplicates(["model", "seed"])
    if seeds.duplicated(["model", "seed"]).any() or runs.duplicated(["model", "seed", "method"]).any():
        raise ValueError("Duplicate model/seed/method rows")
    missing = {(m, s) for m in MODELS for s in (42, 43, 44)} - set(zip(seeds["model"], seeds["seed"]))
    if missing:
        print(f"WARNING: missing runs {sorted(missing)}; tables use the runs found.\n")
    if (runs["num_queries"] != 1000).any():
        raise ValueError("Every test run should use the 1,000 held-out queries")
    return order(runs).sort_values(["model", "method", "seed"]).reset_index(drop=True)


def aggregate(runs):
    grouped = runs.groupby(["model", "method"], observed=True)
    table = grouped[METRICS].agg(["mean", "std"])  # std = sample SD across graph seeds
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table.insert(0, "runs", grouped.size())
    table.insert(1, "effort", grouped.apply(
        lambda g: "-" if g.name[1] == "Exact"
        else f"beam={g['beam_width'].iloc[0]}" if g.name[1] == "PiPNN"
        else f"ef={g['ef'].iloc[0]}",
        include_groups=False,
    ))
    return table


def pretty(table):
    """mean ± sd strings, for reading on screen."""
    out = table[["runs", "effort"]].copy()
    for metric in METRICS:
        digits = 1 if metric == "build_seconds" else 4
        out[metric] = [
            f"{m:.{digits}f} ± {s:.{digits}f}" if pd.notna(s) else f"{m:.{digits}f}"
            for m, s in zip(table[f"{metric}_mean"], table[f"{metric}_std"])
        ]
    return out


def load_sweep(root):
    frames = []
    for model in MODELS:
        path = root / model / "sweep.csv"
        if not path.exists():
            print(f"WARNING: no validation sweep for {model} at {path}\n")
            continue
        frame = pd.read_csv(path)
        selection = json.loads((root / model / "selected_settings.json").read_text())["selected"]
        chosen = {method: (row or {}).get("effort") for method, row in selection.items()}
        frame["selected"] = [chosen.get(m) == e for m, e in zip(frame["method"], frame["effort"])]
        frames.append(frame)
    if not frames:
        return None
    sweep = order(pd.concat(frames, ignore_index=True))
    columns = ["model", "method", "effort", "ann_recall", "relevance_recall", "ndcg",
               "mean_latency_ms", "p95_latency_ms", "sequential_qps", "build_seconds", "selected"]
    return sweep.sort_values(["model", "method", "effort"])[columns].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-root", type=Path, default=Path("results/msmarco_test/232816"))
    parser.add_argument("--sweep-root", type=Path, default=Path("results/msmarco_sweep_500k"))
    parser.add_argument("--corpus-size", type=int, default=500_000)
    parser.add_argument("--output-dir", type=Path, default=Path("results/msmarco_summary_500k"))
    args = parser.parse_args()

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", "{:.4f}".format)

    runs = load_test_runs(args.test_root, args.corpus_size)
    table = aggregate(runs)
    sweep = load_sweep(args.sweep_root)

    print("=== MS MARCO 500K test: mean ± SD over graph seeds (1,000 held-out queries) ===")
    print(pretty(table).to_string(), "\n")
    print("=== Test runs, one row per model/seed/method ===")
    print(runs[["model", "seed", "method", "ann_recall", "relevance_recall", "ndcg",
                "build_seconds", "gpu"]].to_string(index=False), "\n")
    if sweep is not None:
        print("=== Validation sweep (500 queries); selected = fastest effort with ANN recall >= target ===")
        print(sweep.to_string(index=False))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "test_summary.csv")
    runs.to_csv(args.output_dir / "test_runs.csv", index=False)
    if sweep is not None:
        sweep.to_csv(args.output_dir / "validation_sweep.csv", index=False)
    print(f"\nCSV files saved to {args.output_dir}")


if __name__ == "__main__":
    main()
