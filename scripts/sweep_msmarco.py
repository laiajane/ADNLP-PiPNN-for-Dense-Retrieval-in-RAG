"""Tune MS MARCO search effort on a fixed validation subset of a sampled corpus.

Build each index once per embedder. Sweep search effort on fixed vectors,
time single-query retrieval, and select the fastest setting meeting the
predeclared ANN recall target. Held-out test queries are excluded from tuning.
"""

import argparse
import csv
import gc
import importlib.metadata
import json
import os
import platform
import random
import statistics
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import hnswlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from embed_corpus import embed_all_texts, get_model_settings, read_id_and_text
from evaluate_scifact import file_hash, load_relevance_judgments, load_saved_embeddings
from pipnn_gpu import PiPNN, brute_force_topk, make_config
from retrieval_metrics import row_ids_to_document_ids, score_query, score_run, select_search_setting
from retrieve import search


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


def run_model(args, model_key, output):
    model_name, dimension, query_prefix, _ = get_model_settings(model_key)
    corpus_path = Path(f"embeddings/msmarco_{args.size}_{model_key}.npy")
    queries_path = Path(f"data/msmarco/samples/{args.size}/queries.tsv")
    qrels_path = Path(f"data/msmarco/samples/{args.size}/qrels.tsv")
    vectors, corpus_ids = load_saved_embeddings(corpus_path)
    if vectors.shape != (args.size, dimension) or len(vectors) < args.k:
        raise ValueError("Unexpected corpus dimension or fewer than k documents")
    query_ids, query_texts = read_id_and_text(str(queries_path), "queries")
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")
    queries = dict(zip(query_ids, query_texts))
    qrels = load_relevance_judgments(qrels_path)
    pool = sorted(qrels)
    random.Random(args.query_seed).shuffle(pool)
    if len(pool) < args.validation_size + args.test_size:
        raise ValueError("Not enough queries for disjoint validation/test subsets")
    validation_ids = pool[:args.validation_size]
    held_out_ids = pool[args.validation_size:args.validation_size + args.test_size]
    qrels = {qid: qrels[qid] for qid in validation_ids}
    source_ids, _ = read_id_and_text(
        f"data/msmarco/samples/{args.size}/collection.tsv", "corpus"
    )
    if corpus_ids != source_ids:
        raise ValueError("Embedding IDs do not match sample row order")
    if not qrels or set(qrels) - set(queries):
        raise ValueError("Empty validation judgments or missing query text")
    corpus_set = set(corpus_ids)
    if any(pid not in corpus_set for row in qrels.values() for pid in row):
        raise ValueError("Missing judged documents in corpus embeddings")
    selected_ids = sorted(qrels)

    print(f"[{model_key}] Embedding {len(selected_ids)} validation questions", flush=True)
    embedder = SentenceTransformer(model_name, device=args.device)
    query_vectors = embed_all_texts(
        embedder, query_prefix, [queries[qid] for qid in selected_ids], batch_size=32
    )
    if query_vectors.shape != (len(selected_ids), dimension):
        raise ValueError("Unexpected query embedding shape")
    del embedder
    gc.collect()
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()
    np.save(output / "query_vectors.npy", query_vectors)
    (output / "query_ids.json").write_text(json.dumps(selected_ids) + "\n")

    exact_rows = brute_force_topk(vectors, query_vectors, args.k, args.device, chunk=32).cpu().numpy()
    exact_hits = {
        qid: row_ids_to_document_ids(rows.tolist(), corpus_ids)
        for qid, rows in zip(selected_ids, exact_rows)
    }
    exact_summary, _ = score_run(exact_hits, qrels, args.k)
    (output / "exact_summary.json").write_text(json.dumps(exact_summary, indent=2) + "\n")

    input_paths = [
        corpus_path, corpus_path.with_name(corpus_path.stem + "_ids.json"),
        queries_path, qrels_path,
    ]
    manifest = {
        "status": "running", "model": model_key, "model_name": model_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "query_ids": selected_ids, "held_out_query_ids": held_out_ids, "dataset": "msmarco", "corpus_size": len(vectors), "dimensions": dimension,
        "input_sha256": {str(path): file_hash(path) for path in input_paths},
        "query_vector_sha256": file_hash(output / "query_vectors.npy"),
        "build_settings": {
            "HNSW": {"M": 32, "ef_construction": 200},
            "PiPNN": asdict(make_config(dimension, len(vectors), device=args.device, seed=args.seed)),
        },
        "source_sha256": {
            filename: file_hash(Path(__file__).with_name(filename))
            for filename in ("sweep_msmarco.py", "embed_corpus.py", "evaluate_scifact.py", "pipnn_gpu.py", "retrieve.py", "retrieval_metrics.py")
        },
        "host": platform.node(), "python": platform.python_version(),
        "gpu": (
            torch.cuda.get_device_name(torch.device(args.device))
            if torch.device(args.device).type == "cuda" else None
        ),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "hnswlib", "sentence-transformers", "transformers")
        },
        "warmup_queries_per_setting": min(10, len(selected_ids)),
        "timing": "One query at a time through retrieve.search. Includes transfers and conversion to CPU IDs/scores. Excludes embedding, metric calculation, and file writes. GPU synchronized. Use per-query median of repeats, then average across queries for selection.",
        "hardware_comparison": "PiPNN uses the requested device; HNSW uses allocated CPU threads. Sequential QPS is derived from single-query latency, not batched throughput.",
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    rows = []
    fields = [
        "model", "method", "effort", "k", "num_queries", "seed", "build_seconds",
        "ann_recall", "relevance_recall", "ndcg", "mean_latency_ms",
        "p50_latency_ms", "p95_latency_ms", "sequential_qps",
    ]
    with (
        (output / "sweep.csv").open("w", newline="") as summary_stream,
        (output / "per_query.csv").open("w", newline="") as query_stream,
        (output / "retrieved.jsonl").open("w") as hits_stream,
    ):
        summary_writer = csv.DictWriter(summary_stream, fieldnames=fields)
        summary_writer.writeheader()
        query_writer = csv.DictWriter(query_stream, fieldnames=[
            "model", "method", "effort", "query_id", "ann_recall",
            "relevance_recall", "ndcg", "median_latency_ms", "repeat_latency_ms",
        ])
        query_writer.writeheader()
        for method in ("PiPNN", "HNSW"):
            print(f"[{model_key}] Building {method} once for all search settings", flush=True)
            synchronize(args.device)
            started = time.perf_counter()
            if method == "PiPNN":
                index = PiPNN(make_config(dimension, len(vectors), device=args.device, seed=args.seed)).build(vectors)
            else:
                index = hnswlib.Index(space="ip", dim=dimension)
                index.init_index(max_elements=len(vectors), M=32, ef_construction=200, random_seed=args.seed)
                index.set_num_threads(args.threads)
                index.add_items(vectors, np.arange(len(vectors)), num_threads=args.threads)
            synchronize(args.device)
            build_seconds = time.perf_counter() - started

            for effort in args.efforts:
                if method == "PiPNN":
                    index.cfg.beam_width = effort
                else:
                    index.set_ef(effort)
                for vector in query_vectors[:min(10, len(query_vectors))]:
                    search(index, vector, k=args.k)
                synchronize(args.device)
                durations = [[] for _ in selected_ids]
                hits = {}
                for repeat in range(args.repeats):
                    order = list(range(len(selected_ids)))
                    random.Random(args.seed + repeat).shuffle(order)
                    for position, query_index in enumerate(order, 1):
                        vector = query_vectors[query_index]
                        if method == "PiPNN":
                            synchronize(args.device)
                        started = time.perf_counter()
                        result = search(index, vector, k=args.k)
                        if method == "PiPNN":
                            synchronize(args.device)
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        durations[query_index].append(elapsed_ms)
                        document_ids = row_ids_to_document_ids([row_id for row_id, _ in result], corpus_ids)
                        if len(document_ids) != args.k or any(not np.isfinite(score) for _, score in result):
                            raise ValueError("Invalid top-k search result")
                        qid = selected_ids[query_index]
                        if repeat == 0:
                            hits[qid] = document_ids
                            hits_stream.write(json.dumps({"method": method, "effort": effort, "query_id": qid, "document_ids": document_ids}) + "\n")
                        elif hits[qid] != document_ids:
                            raise ValueError("Search results changed between timing repetitions")
                        if position % 200 == 0:
                            print(f"[{model_key}] {method} effort={effort} repeat={repeat + 1}/{args.repeats}: {position}/{len(selected_ids)} queries", flush=True)
                summary, per_query = score_run(hits, qrels, args.k)
                latencies = []
                for query_index, qid in enumerate(selected_ids):
                    metrics = per_query[qid]
                    metrics["ann_recall"] = score_query(hits[qid], {pid: 1 for pid in exact_hits[qid]}, args.k)["relevance_recall"]
                    latency = statistics.median(durations[query_index])
                    latencies.append(latency)
                    query_writer.writerow(dict(model=model_key, method=method, effort=effort, query_id=qid, **metrics, median_latency_ms=latency, repeat_latency_ms=json.dumps(durations[query_index])))
                mean_latency = statistics.mean(latencies)
                row = dict(
                    model=model_key,
                    method=method,
                    effort=effort,
                    k=args.k,
                    num_queries=len(selected_ids),
                    seed=args.seed,
                    build_seconds=build_seconds,
                    ann_recall=statistics.mean(item["ann_recall"] for item in per_query.values()),
                    **summary,
                    mean_latency_ms=mean_latency,
                    p50_latency_ms=float(np.percentile(latencies, 50)),
                    p95_latency_ms=float(np.percentile(latencies, 95)),
                    sequential_qps=1000 / mean_latency,
                )
                rows.append(row)
                summary_writer.writerow(row)
                summary_stream.flush()
                query_stream.flush()
                hits_stream.flush()
                print(f"[{model_key}] {method} effort={effort}: ANN recall={row['ann_recall']:.4f}, relevance recall={row['relevance_recall']:.4f}, mean latency={mean_latency:.3f} ms", flush=True)
            del index
            gc.collect()
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()

    selected = {}
    for method in ("PiPNN", "HNSW"):
        choice = select_search_setting([row for row in rows if row["method"] == method], args.target)
        selected[method] = choice
        if choice is None:
            print(f"[{model_key}] {method}: target {args.target:.2f} unreachable", flush=True)
        else:
            print(f"[{model_key}] SELECTED {method}: effort={choice['effort']}, ANN recall={choice['ann_recall']:.4f}, latency={choice['mean_latency_ms']:.3f} ms", flush=True)
    (output / "selected_settings.json").write_text(json.dumps({"ann_recall_target": args.target, "model": model_key, "selected": selected}, indent=2) + "\n")
    manifest["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=[100000, 500000, 1000000], default=100000)
    parser.add_argument("--query-seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--models", nargs="+", choices=["e5", "bge"], default=["e5", "bge"])
    parser.add_argument("--efforts", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--target", type=float, default=.95)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    parser.add_argument("--output-dir", type=Path, default=Path("results/msmarco_sweep"))
    args = parser.parse_args()
    if min(args.validation_size, args.test_size) < 1 or args.k < 1 or args.repeats < 1 or args.threads < 1 or not 0 < args.target <= 1:
        raise ValueError("Invalid k, repeats, threads, or recall target")
    if any(effort < args.k for effort in args.efforts) or len(set(args.efforts)) != len(args.efforts):
        raise ValueError("Search efforts must be unique and at least k")
    if len(set(args.models)) != len(args.models):
        raise ValueError("Models must be unique")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and args.threads > int(allocation):
        raise ValueError("Thread count exceeds SLURM allocation")
    torch.set_num_threads(args.threads)
    output = args.output_dir / (f"msmarco-{args.size}-validation-" + uuid.uuid4().hex)
    output.mkdir(parents=True, exist_ok=False)
    print(f"Sweep results: {output}", flush=True)
    for model_key in args.models:
        model_output = output / model_key
        model_output.mkdir()
        run_model(args, model_key, model_output)
    (output / "completed.json").write_text(json.dumps({"models": args.models, "status": "completed"}) + "\n")
    print(f"Validation search sweep completed successfully. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
