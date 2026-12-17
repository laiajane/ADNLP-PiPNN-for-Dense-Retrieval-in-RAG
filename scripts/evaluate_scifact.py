"""Evaluate PiPNN and HNSW on SciFact or MS MARCO relevance judgments.

Extends Simon's evaluator with strict input checks, TSV support, bounded
CPU threads, per-query scores and a separate output directory per run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import hnswlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from embed_corpus import get_model_settings, read_id_and_text
from pipnn_gpu import PiPNN, brute_force_topk, make_config
from retrieve import embed_query, search
from retrieval_metrics import row_ids_to_document_ids, score_query, score_run


def load_saved_embeddings(path):
    path = Path(path)
    vectors = np.load(path, mmap_mode="r")
    ids = json.loads(path.with_name(path.stem + "_ids.json").read_text())
    if vectors.ndim != 2 or len(ids) != vectors.shape[0]:
        raise ValueError(f"Embedding/ID shape mismatch in {path}")
    ids = [str(pid) for pid in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Embedding ID file contains duplicate IDs")
    # Chunk checks to avoid temporary arrays the size of the whole corpus.
    for offset in range(0, len(vectors), 4096):
        chunk = vectors[offset:offset + 4096]
        if not np.isfinite(chunk).all():
            raise ValueError("Embeddings contain non-finite values")
        if not np.allclose(np.linalg.norm(chunk, axis=1), 1, atol=1e-3):
            raise ValueError("Expected normalized embeddings from embed_corpus.py")
    return np.array(vectors, dtype=np.float32, order="C", copy=True), ids


def load_relevance_judgments(path):
    qrels = {}
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if fields == ["query-id", "corpus-id", "score"]:
                continue
            if len(fields) == 3:
                qid, pid, score = fields
            elif len(fields) == 4:
                qid, _, pid, score = fields
            else:
                raise ValueError(f"Invalid qrels row {number}")
            score = int(score)
            if score < 0 or pid in qrels.get(qid, {}):
                raise ValueError(f"Negative or duplicate judgment at row {number}")
            qrels.setdefault(qid, {})[pid] = score
    return qrels


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["e5", "bge"])
    parser.add_argument("--dataset", choices=["scifact", "msmarco"], default="scifact")
    parser.add_argument("--corpus-embeddings")
    parser.add_argument("--queries")
    parser.add_argument("--qrels")
    parser.add_argument("--query-embeddings", help="Optional saved query vectors, with matching _ids.json")
    parser.add_argument("--query-ids", help="Optional fixed query subset, one ID per line")
    parser.add_argument("--split", choices=["validation", "test"], default="test", help="Run label; supply the corresponding query IDs and judgments")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-seed", type=int, default=42)
    parser.add_argument("--msmarco-validation-size", type=int, default=500)
    parser.add_argument("--msmarco-test-size", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    parser.add_argument("--beam-width", type=int, default=128)
    parser.add_argument("--M", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--results", type=Path, help="Optional additional summary CSV; must not exist")
    args = parser.parse_args()
    if args.k < 1 or args.threads < 1 or min(args.beam_width, args.M, args.ef_construction, args.ef) < 1:
        raise ValueError("k, thread count and search/build parameters must be positive")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and args.threads > int(allocation):
        raise ValueError("Thread count exceeds the SLURM CPU allocation")
    if args.results and args.results.exists():
        raise FileExistsError(args.results)
    if args.dataset == "msmarco" and not all((args.corpus_embeddings, args.queries, args.qrels)):
        raise ValueError("MS MARCO requires explicit corpus embeddings, queries and qrels paths")
    args.corpus_embeddings = args.corpus_embeddings or f"data/scifact/corpus_{args.model}.npy"
    args.queries = args.queries or "data/scifact/queries.jsonl"
    args.qrels = args.qrels or ("data/scifact/qrels/train.tsv" if args.split == "validation" else "data/scifact/qrels/test.tsv")
    if args.dataset == "scifact" and args.split == "validation" and Path(args.qrels).name == "test.tsv":
        raise ValueError("Use SciFact training judgments for validation, not test.tsv")
    torch.set_num_threads(args.threads)
    name, dim, prefix, _ = get_model_settings(args.model)
    vectors, corpus_ids = load_saved_embeddings(args.corpus_embeddings)
    if vectors.shape[1] != dim or len(vectors) < args.k:
        raise ValueError("Unexpected dimension or fewer than k corpus vectors")
    query_ids, query_texts = read_id_and_text(args.queries, "queries")
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query IDs")
    queries = dict(zip(query_ids, query_texts))
    qrels = load_relevance_judgments(args.qrels)
    if args.dataset == "msmarco" and not args.query_ids:
        pool = sorted(qrels)
        random.Random(args.query_seed).shuffle(pool)
        validation_size = args.msmarco_validation_size
        test_size = args.msmarco_test_size
        if min(validation_size, test_size) < 1 or len(pool) < validation_size + test_size:
            raise ValueError("Not enough judged queries for the requested disjoint MS MARCO subsets")
        selected = pool[:validation_size] if args.split == "validation" else pool[validation_size:validation_size + test_size]
        qrels = {qid: qrels[qid] for qid in selected}
    if args.query_ids:
        selected = Path(args.query_ids).read_text().splitlines()
        if len(set(selected)) != len(selected) or not selected or any(not qid for qid in selected):
            raise ValueError("Query subset must be nonempty and contain unique, nonempty IDs")
        if set(selected) - set(qrels):
            raise ValueError("Selected queries are missing judgments")
        qrels = {qid: qrels[qid] for qid in selected}
    if not qrels or any(not any(value > 0 for value in row.values()) for row in qrels.values()):
        raise ValueError("Every evaluation query needs positive judgments")
    if set(qrels) - set(queries):
        raise ValueError("Some judged queries are missing query text")
    corpus_id_set = set(corpus_ids)
    if any(pid not in corpus_id_set for row in qrels.values() for pid in row):
        raise ValueError("Some judged documents are missing from the corpus embeddings")
    selected_ids = sorted(qrels)

    saved_queries = None
    if args.query_embeddings:
        query_vectors, saved_ids = load_saved_embeddings(args.query_embeddings)
        if query_vectors.shape[1] != dim or set(selected_ids) - set(saved_ids):
            raise ValueError("Saved query vectors have wrong dimensions or missing IDs")
        saved_queries = dict(zip(saved_ids, query_vectors))
    model = None if saved_queries is not None else SentenceTransformer(name, device=args.device)
    qvectors = np.stack([
        saved_queries[qid] if saved_queries is not None else embed_query(queries[qid], model, prefix)
        for qid in selected_ids
    ])
    if model is not None:
        del model
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()

    run_name = f"{args.dataset}-{args.model}-{args.split}-{uuid.uuid4().hex}"
    output = args.output_dir / run_name
    output.mkdir(parents=True, exist_ok=False)
    input_paths = [
        args.corpus_embeddings,
        Path(args.corpus_embeddings).with_name(Path(args.corpus_embeddings).stem + "_ids.json"),
        args.queries,
        args.qrels,
    ]
    if args.query_embeddings:
        input_paths.extend([
            args.query_embeddings,
            Path(args.query_embeddings).with_name(Path(args.query_embeddings).stem + "_ids.json"),
        ])
    recorded_arguments = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    package_versions = {
        package: importlib.metadata.version(package)
        for package in ("torch", "numpy", "hnswlib", "sentence-transformers", "transformers")
    }
    manifest = {
        "status": "running", "arguments": recorded_arguments, "package_versions": package_versions,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(), "python": platform.python_version(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(torch.device(args.device)) if torch.device(args.device).type == "cuda" else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "corpus_size": len(vectors), "dimensions": dim, "query_ids": selected_ids,
        "input_sha256": {str(path): file_hash(path) for path in input_paths},
        "ndcg_gain": "linear relevance; macro average over all selected queries",
        "timing": "Build times exclude embedding and input validation. PiPNN includes host-to-device transfer. HNSW is CPU; PiPNN uses the requested device.",
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Computing exact top-k reference", flush=True)
    exact_rows = brute_force_topk(vectors, qvectors, args.k, args.device, chunk=32).cpu().numpy()
    exact_hits = {
        qid: row_ids_to_document_ids(rows.tolist(), corpus_ids)
        for qid, rows in zip(selected_ids, exact_rows)
    }
    exact_summary, exact_per_query = score_run(exact_hits, qrels, args.k)
    summaries = [dict(model=args.model, method="Exact", k=args.k, num_queries=len(selected_ids), build_seconds=0.0, **exact_summary, ann_recall=1.0)]
    with (output / "per_query.csv").open("w", newline="") as metrics_stream, (output / "retrieved.jsonl").open("w") as hits_stream:
        writer = csv.DictWriter(metrics_stream, fieldnames=["method", "query_id", "relevance_recall", "ndcg", "ann_recall"])
        writer.writeheader()
        for qid, row in exact_per_query.items():
            writer.writerow(dict(method="Exact", query_id=qid, **row, ann_recall=1.0))
            hits_stream.write(json.dumps({"method": "Exact", "query_id": qid, "document_ids": exact_hits[qid]}) + "\n")
        for method in ("PiPNN", "HNSW"):
            print(f"Building {method}", flush=True)
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            if method == "PiPNN":
                index = PiPNN(make_config(dim, len(vectors), device=args.device, seed=args.seed, beam_width=args.beam_width)).build(vectors)
            else:
                index = hnswlib.Index(space="ip", dim=dim)
                index.init_index(max_elements=len(vectors), M=args.M, ef_construction=args.ef_construction, random_seed=args.seed)
                index.set_num_threads(args.threads)
                index.add_items(vectors, np.arange(len(vectors)), num_threads=args.threads)
                index.set_ef(max(args.ef, args.k))
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize()
            build_seconds = time.perf_counter() - start
            hits = {}
            for qid, vector in zip(selected_ids, qvectors):
                rows = search(index, vector, k=args.k)
                document_ids = row_ids_to_document_ids([row_id for row_id, _ in rows], corpus_ids)
                if any(not np.isfinite(score) for _, score in rows):
                    raise ValueError("Search returned non-finite scores")
                hits[qid] = document_ids
                hits_stream.write(json.dumps({"method": method, "query_id": qid, "document_ids": document_ids, "scores": [float(score) for _, score in rows]}) + "\n")
            summary, per_query = score_run(hits, qrels, args.k)
            for qid, row in per_query.items():
                exact_judgments = {pid: 1 for pid in exact_hits[qid]}
                row["ann_recall"] = score_query(hits[qid], exact_judgments, args.k)["relevance_recall"]
                writer.writerow(dict(method=method, query_id=qid, **row))
            summary["ann_recall"] = sum(row["ann_recall"] for row in per_query.values()) / len(per_query)
            summaries.append(dict(model=args.model, method=method, k=args.k, num_queries=len(selected_ids), build_seconds=build_seconds, **summary))
            print(f"{method}: {summary}", flush=True)
            del index
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()
    def save_summary(path):
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    save_summary(output / "summary.csv")
    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        save_summary(args.results)
    manifest["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Evaluation completed successfully. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
