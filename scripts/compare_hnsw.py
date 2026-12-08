"""
compare_hnsw.py - Benchmark PiPNN (GPU, pipnn_gpu.py) against HNSW (hnswlib).

Measures, on the same data and with the same distance (inner product on
L2-normalized vectors, i.e. cosine):
    * build time                      (PiPNN with 1..N replicas vs HNSW)
    * recall@k vs QPS curves          (beam width sweep vs ef sweep)
    * QPS at fixed recall targets     (0.90 / 0.95 / 0.99)
    * average graph degree and PiPNN peak GPU memory

Install:
    pip install hnswlib matplotlib          # hnswlib compiles from source (needs g++/MSVC)
    # or: conda install -c conda-forge hnswlib matplotlib

Examples:
    python compare_hnsw.py                                   # synthetic, 200k x 128
    python compare_hnsw.py --n 1000000 --dim 128 --replicas 1 2
    python compare_hnsw.py --data base.fvecs --n 1000000     # .npy / .fvecs / .fbin
    python compare_hnsw.py --data base.fbin --queries-file q.fbin

Note on fairness: PiPNN searches in *batches on the GPU* while hnswlib searches
on the CPU (multi-threaded). Build time is the primary comparison; QPS numbers
are only indicative of each implementation on its own hardware.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch

try:
    import hnswlib
except ImportError as e:  # pragma: no cover
    raise SystemExit("hnswlib is required: pip install hnswlib") from e

from pipnn_gpu import PiPNN, brute_force_topk, make_config


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
def load_vectors(path: str, max_n: int | None = None) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        x = np.load(path, mmap_mode="r")
        x = x[:max_n] if max_n else x
        return np.ascontiguousarray(x, dtype=np.float32)
    if ext == ".fvecs":
        raw = np.fromfile(path, dtype=np.int32)
        d = int(raw[0])
        rows = raw.reshape(-1, d + 1)
        rows = rows[:max_n] if max_n else rows
        return np.ascontiguousarray(rows[:, 1:]).view(np.float32).copy()
    if ext == ".fbin":  # big-ann-benchmarks format: int32 n, int32 d, then float32 data
        n, d = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
        cnt = min(n, max_n) if max_n else n
        return np.fromfile(path, dtype=np.float32, count=cnt * d, offset=8).reshape(cnt, d)
    raise ValueError(f"Unsupported format: {ext} (use .npy, .fvecs or .fbin)")


def synthetic(n: int, d: int, seed: int = 0, n_clusters: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, d)).astype(np.float32)
    lab = rng.integers(0, n_clusters, n)
    return centers[lab] + 0.6 * rng.standard_normal((n, d)).astype(np.float32)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def recall(approx: np.ndarray, gt: np.ndarray) -> float:
    """recall@k: fraction of the exact k neighbors found (order ignored)."""
    hits = (approx[:, :, None] == gt[:, None, :]).any(2).sum()
    return float(hits) / gt.size


def best_time(fn, repeats: int):
    """Run fn() `repeats` times, return (last output, best wall time)."""
    best, out = float("inf"), None
    for _ in range(repeats):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        best = min(best, time.perf_counter() - t)
    return out, best


def qps_at(rows: list[dict], target: float) -> float | None:
    ok = [r["qps"] for r in rows if r["recall"] >= target]
    return max(ok) if ok else None


# ─────────────────────────────────────────────────────────────────────────────
# HNSW
# ─────────────────────────────────────────────────────────────────────────────
def run_hnsw(X, Q, gt, args):
    n, d = X.shape
    idx = hnswlib.Index(space="ip", dim=d)           # distance = 1 - <a,b>, same as PiPNN
    idx.init_index(max_elements=n, ef_construction=args.ef_construction, M=args.M,
                   random_seed=args.seed)
    idx.set_num_threads(args.threads)
    print(f"\n[HNSW] building (M={args.M}, efConstruction={args.ef_construction}, "
          f"threads={args.threads}) ...", flush=True)
    t = time.perf_counter()
    idx.add_items(X, np.arange(n), num_threads=args.threads)
    build_s = time.perf_counter() - t
    print(f"[HNSW] build time: {build_s:.1f}s", flush=True)

    rows = []
    for ef in args.ef_list:
        idx.set_ef(max(ef, args.k))
        (labels, _), dt = best_time(lambda: idx.knn_query(Q, k=args.k, num_threads=args.threads),
                                    args.repeats)
        rows.append(dict(method="HNSW", build_s=build_s, param=f"ef={ef}",
                         recall=recall(labels, gt), qps=len(Q) / dt))
    return rows, build_s


# ─────────────────────────────────────────────────────────────────────────────
# PiPNN
# ─────────────────────────────────────────────────────────────────────────────
def run_pipnn(X, Q, gt, args, replicas: int):
    n, d = X.shape
    name = f"PiPNN-{replicas}rep"
    cfg = make_config(d, n, device=args.device, num_replicas=replicas, seed=args.seed,
                      store_dtype="float16" if args.fp16 else "float32", verbose=args.pipnn_verbose,
                      back_edge=not args.no_back_edge)
    dev_is_cuda = torch.device(args.device).type == "cuda"
    if dev_is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print(f"\n[{name}] building (device={args.device}, R={cfg.max_degree}, "
          f"leaf={cfg.leaf_size}) ...", flush=True)
    sync()
    t = time.perf_counter()
    index = PiPNN(cfg).build(X)          # includes host->device transfer
    sync()
    build_s = time.perf_counter() - t
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev_is_cuda else float("nan")
    deg = (index.graph >= 0).sum(1).float().mean().item()
    print(f"[{name}] build time: {build_s:.1f}s | mean degree {deg:.1f} | "
          f"peak GPU mem {peak:.2f} GiB", flush=True)

    index.search(Q[: min(64, len(Q))], k=args.k, beam_width=args.beam_list[0])  # warm-up
    rows = []
    for L in args.beam_list:
        (ids, _), dt = best_time(
            lambda: index.search(Q, k=args.k, beam_width=L, batch=args.pipnn_batch), args.repeats)
        rows.append(dict(method=name, build_s=build_s, param=f"beam={L}",
                         recall=recall(ids.cpu().numpy(), gt), qps=len(Q) / dt))
    extra = dict(deg=deg, peak_gib=peak)
    del index
    if dev_is_cuda:
        torch.cuda.empty_cache()
    return rows, build_s, extra


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="PiPNN (GPU) vs HNSW benchmark")
    ap.add_argument("--data", help=".npy / .fvecs / .fbin base file (default: synthetic)")
    ap.add_argument("--queries-file", help="separate query file (default: hold out --queries "
                                           "vectors from the data)")
    ap.add_argument("--n", type=int, default=200_000, help="number of base vectors")
    ap.add_argument("--dim", type=int, default=128, help="dimension (synthetic data only)")
    ap.add_argument("--queries", type=int, default=2000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16", action="store_true", help="store vectors as float16 in PiPNN")
    ap.add_argument("--no-back-edge", action="store_true",
                    help="disable PiPNN's back-edge consolidation pass")
    ap.add_argument("--pipnn-verbose", action="store_true",
                    help="print PiPNN per-phase build times (partition / leaves / prune / ...)")
    ap.add_argument("--replicas", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--pipnn-batch", type=int, default=1024, help="queries per GPU batch")
    ap.add_argument("--beam-list", type=int, nargs="+", default=[10, 16, 24, 32, 48, 64, 96, 128, 256])
    ap.add_argument("--M", type=int, default=32, help="HNSW M (level-0 degree = 2*M = 64)")
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef-list", type=int, nargs="+", default=[10, 16, 24, 32, 48, 64, 96, 128, 256, 512])
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--repeats", type=int, default=3, help="search timing repeats (best of)")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.90, 0.95, 0.99])
    ap.add_argument("--csv", default="compare_hnsw_results.csv")
    ap.add_argument("--plot", default="compare_hnsw.png")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    # ---- data (always L2-normalized so that dot product == cosine) ----------
    if args.data:
        base = load_vectors(args.data, args.n + (0 if args.queries_file else args.queries))
    else:
        base = synthetic(args.n + (0 if args.queries_file else args.queries), args.dim, args.seed)
    if args.queries_file:
        Q = load_vectors(args.queries_file, args.queries)
        X = base[: args.n]
    else:
        Q, X = base[-args.queries:], base[: -args.queries]
    X, Q = l2_normalize(X).astype(np.float32), l2_normalize(Q).astype(np.float32)
    X, Q = np.ascontiguousarray(X), np.ascontiguousarray(Q)
    print(f"base: {X.shape}, queries: {Q.shape}, k={args.k}, device={args.device}, "
          f"cpu threads={args.threads}")

    print("computing exact ground truth (GPU brute force) ...", flush=True)
    gt = brute_force_topk(X, Q, args.k, args.device).cpu().numpy()

    # ---- run -----------------------------------------------------------------
    results: dict[str, list[dict]] = {}
    builds: dict[str, float] = {}
    extras: dict[str, dict] = {}

    rows, b = run_hnsw(X, Q, gt, args)
    results["HNSW"], builds["HNSW"] = rows, b

    for r in args.replicas:
        rows, b, ex = run_pipnn(X, Q, gt, args, r)
        name = f"PiPNN-{r}rep"
        results[name], builds[name], extras[name] = rows, b, ex

    # ---- report --------------------------------------------------------------
    print("\n" + "=" * 72)
    print(f"{'method':<14}{'param':<12}{'recall@' + str(args.k):>12}{'QPS':>14}")
    print("-" * 72)
    for name, rows in results.items():
        for r in rows:
            print(f"{name:<14}{r['param']:<12}{r['recall']:>12.4f}{r['qps']:>14,.0f}")
        print("-" * 72)

    print(f"\nBuild time (s)  [HNSW / PiPNN speedup]")
    for name, b in builds.items():
        if name == "HNSW":
            sp = ""
        else:
            ratio = builds["HNSW"] / b
            sp = (f"   -> {ratio:.2f}x faster than HNSW" if ratio >= 1
                  else f"   -> {1 / ratio:.2f}x SLOWER than HNSW")
        print(f"  {name:<14}{b:>9.1f}{sp}")

    print("\nQPS at recall target  (best operating point reaching the target)")
    header = f"  {'method':<14}" + "".join(f"{'>=' + str(t):>14}" for t in args.targets)
    print(header)
    for name, rows in results.items():
        cells = []
        for t in args.targets:
            q = qps_at(rows, t)
            cells.append(f"{q:>14,.0f}" if q else f"{'n/a':>14}")
        print(f"  {name:<14}" + "".join(cells))
    for name, ex in extras.items():
        print(f"\n{name}: mean degree {ex['deg']:.1f}, peak GPU memory {ex['peak_gib']:.2f} GiB")

    # ---- CSV -----------------------------------------------------------------
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "build_s", "param", "recall", "qps"])
        w.writeheader()
        for rows in results.values():
            w.writerows(rows)
    print(f"\nresults saved to {args.csv}")

    # ---- plot ----------------------------------------------------------------
    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
            for name, rows in results.items():
                rr = sorted(rows, key=lambda r: r["recall"])
                ax[0].plot([r["recall"] for r in rr], [r["qps"] for r in rr], "o-",
                           label=f"{name} (build {builds[name]:.0f}s)")
            ax[0].set_yscale("log")
            ax[0].set_xlabel(f"recall@{args.k}")
            ax[0].set_ylabel("QPS")
            ax[0].set_title("QPS vs recall")
            ax[0].grid(True, which="both", alpha=0.3)
            ax[0].legend()
            names = list(builds)
            ax[1].bar(names, [builds[k] for k in names])
            ax[1].set_ylabel("build time (s)")
            ax[1].set_title("Index construction time")
            plt.setp(ax[1].get_xticklabels(), rotation=20)
            fig.tight_layout()
            fig.savefig(args.plot, dpi=130)
            print(f"plot saved to {args.plot}")
        except ImportError:
            print("matplotlib not installed: skipping plot (pip install matplotlib)")


if __name__ == "__main__":
    main()
