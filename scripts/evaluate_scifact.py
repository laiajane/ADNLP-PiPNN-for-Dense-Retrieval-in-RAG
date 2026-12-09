"""
evaluate_scifact.py: recall at 10 and nDCG at 10 for SciFact.

Builds one PiPNN index and one HNSW index from the same precomputed SciFact
corpus embeddings, made by embed_corpus.py, embeds every SciFact test query
live with retrieve.py's embed_query, searches both indexes with
retrieve.py's search, and reports recall at 10 and nDCG at 10 per index
against the SciFact qrels. A test query is any query id that appears in
qrels.

Install:
    pip install hnswlib

Examples:
    python evaluate_scifact.py --model e5
    python evaluate_scifact.py --model bge
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os

import hnswlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from pipnn_gpu import PiPNN, make_config
from retrieve import embed_query, search

MODELS = {
    "e5": ("intfloat/e5-small-v2", 384, "query: ", "passage: "),
    "bge": (
        "BAAI/bge-base-en-v1.5",
        768,
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
}

RESULTS_FIELDS = ["model", "method", "k", "num_queries", "recall", "ndcg"]


def get_model_settings(key: str) -> tuple[str, int, str, str]:
    """Return name, dimension, query prefix, and passage prefix for a model key."""
    return MODELS[key]


def load_saved_embeddings(path: str) -> tuple[np.ndarray, list[str]]:
    """Load corpus vectors and the ids saved alongside them by embed_corpus.py."""
    vectors = np.load(path)
    ids_path = path[:-4] + "_ids.json"
    with open(ids_path, encoding="utf-8") as stream:
        ids = json.load(stream)
    if len(ids) != vectors.shape[0]:
        raise ValueError(f"Row count mismatch between {path} and {ids_path}")
    return vectors.astype(np.float32), ids


def load_questions(path: str) -> dict[str, str]:
    """Read SciFact queries.jsonl into a query id to text map."""
    queries = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            queries[row["_id"]] = row.get("text", "")
    return queries


def load_relevance_judgments(path: str) -> dict[str, dict[str, int]]:
    """Read SciFact qrels test.tsv into query id to corpus id to relevance."""
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for row in reader:
            qid, pid, score = row["query-id"], row["corpus-id"], int(row["score"])
            qrels.setdefault(qid, {})[pid] = score
    return qrels


def build_pipnn(vectors: np.ndarray, device: str, seed: int, beam_width: int | None) -> PiPNN:
    """Build a PiPNN index from real corpus vectors."""
    n, dim = vectors.shape
    overrides = {"seed": seed}
    if beam_width:
        overrides["beam_width"] = beam_width
    cfg = make_config(dim, n, device=device, **overrides)
    return PiPNN(cfg).build(vectors)


def build_hnsw(
    vectors: np.ndarray, M: int, ef_construction: int, ef: int, seed: int, k: int
) -> hnswlib.Index:
    """Build an HNSW index from real corpus vectors, same convention as compare_hnsw.py."""
    n, dim = vectors.shape
    index = hnswlib.Index(space="ip", dim=dim)
    index.init_index(max_elements=n, M=M, ef_construction=ef_construction, random_seed=seed)
    index.set_num_threads(os.cpu_count() or 1)
    index.add_items(vectors, np.arange(n))
    index.set_ef(max(ef, k))
    return index


def discounted_cumulative_gain(relevances: list[int], k: int) -> float:
    """Discounted cumulative gain for the first k relevance values."""
    return sum(rel / math.log2(i + 1) for i, rel in enumerate(relevances[:k], start=1))


def score_index(index_name: str, hits_by_query: dict, qrels: dict, k: int) -> tuple[float, float, int]:
    """Average recall at k and nDCG at k for one index's results."""
    recalls, ndcgs = [], []
    for qid, retrieved in hits_by_query.items():
        relevant = {pid for pid, score in qrels[qid].items() if score > 0}
        if not relevant:
            continue
        retrieved_ids = [pid for pid, _ in retrieved[:k]]
        recalls.append(len(set(retrieved_ids) & relevant) / len(relevant))
        ideal = discounted_cumulative_gain(sorted(qrels[qid].values(), reverse=True), k)
        actual = discounted_cumulative_gain([qrels[qid].get(pid, 0) for pid in retrieved_ids], k)
        ndcgs.append(actual / ideal if ideal > 0 else 0.0)
    num_queries = len(recalls)
    recall = sum(recalls) / num_queries if num_queries else 0.0
    ndcg = sum(ndcgs) / num_queries if num_queries else 0.0
    print(
        f"{index_name}: recall at {k} = {recall:.4f}, nDCG at {k} = {ndcg:.4f}, "
        f"over {num_queries} queries",
        flush=True,
    )
    return recall, ndcg, num_queries


def save_results(path: str, model: str, rows: list[dict]) -> None:
    """Replace this model's rows in the results file, keep every other model's rows."""
    existing = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    kept = [row for row in existing if row["model"] != model]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULTS_FIELDS)
        writer.writeheader()
        writer.writerows(kept + rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["e5", "bge"])
    parser.add_argument("--corpus-embeddings", default=None)
    parser.add_argument("--queries", default="data/scifact/queries.jsonl")
    parser.add_argument("--qrels", default="data/scifact/qrels/test.tsv")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--M", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef", type=int, default=200)
    parser.add_argument("--results", default="scripts/evaluate_scifact_results.csv")
    args = parser.parse_args()

    corpus_path = args.corpus_embeddings or f"data/scifact/corpus_{args.model}.npy"
    name, dim, query_prefix, _ = get_model_settings(args.model)

    print(f"Loading corpus embeddings from {corpus_path}", flush=True)
    vectors, corpus_ids = load_saved_embeddings(corpus_path)
    if vectors.shape[1] != dim:
        raise ValueError(f"Embedding dimension {vectors.shape[1]} does not match {name}")

    print("Building PiPNN index", flush=True)
    pipnn_index = build_pipnn(vectors, args.device, args.seed, args.beam_width)
    print("Building HNSW index", flush=True)
    hnsw_index = build_hnsw(vectors, args.M, args.ef_construction, args.ef, args.seed, args.k)

    queries = load_questions(args.queries)
    qrels = load_relevance_judgments(args.qrels)
    test_query_ids = sorted(set(qrels) & set(queries))
    print(f"Evaluating {len(test_query_ids)} test queries", flush=True)

    print(f"Loading {name}", flush=True)
    model = SentenceTransformer(name, device=args.device)

    pipnn_hits: dict[str, list[tuple[str, float]]] = {}
    hnsw_hits: dict[str, list[tuple[str, float]]] = {}
    for qid in test_query_ids:
        vector = embed_query(queries[qid], model, query_prefix)
        pipnn_rows = search(pipnn_index, vector, k=args.k)
        hnsw_rows = search(hnsw_index, vector, k=args.k)
        pipnn_hits[qid] = [(corpus_ids[row_id], score) for row_id, score in pipnn_rows]
        hnsw_hits[qid] = [(corpus_ids[row_id], score) for row_id, score in hnsw_rows]

    pipnn_recall, pipnn_ndcg, num_queries = score_index("PiPNN", pipnn_hits, qrels, args.k)
    hnsw_recall, hnsw_ndcg, _ = score_index("HNSW", hnsw_hits, qrels, args.k)

    rows = [
        dict(model=args.model, method="PiPNN", k=args.k, num_queries=num_queries,
             recall=pipnn_recall, ndcg=pipnn_ndcg),
        dict(model=args.model, method="HNSW", k=args.k, num_queries=num_queries,
             recall=hnsw_recall, ndcg=hnsw_ndcg),
    ]
    save_results(args.results, args.model, rows)
    print(f"Results saved to {args.results}", flush=True)
    print("Evaluation completed successfully.", flush=True)


if __name__ == "__main__":
    main()
