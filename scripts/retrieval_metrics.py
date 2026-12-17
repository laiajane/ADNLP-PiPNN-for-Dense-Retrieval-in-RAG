"""Retrieval scoring with explicit query coverage and unique document IDs."""

import math


def score_query(retrieved_ids, judgments, k=10):
    if k < 1:
        raise ValueError("k must be positive")
    if len(retrieved_ids) > k:
        raise ValueError("Supply at most k results")
    if len(set(retrieved_ids)) != len(retrieved_ids):
        raise ValueError("Duplicate document IDs in retrieved results")
    if any(not isinstance(value, int) or value < 0 for value in judgments.values()):
        raise ValueError("Relevance labels must be nonnegative integers")
    relevant = {pid for pid, value in judgments.items() if value > 0}
    if not relevant:
        raise ValueError("Query has no positive relevance judgments")
    recall = len(set(retrieved_ids) & relevant) / len(relevant)
    gains = [judgments.get(pid, 0) for pid in retrieved_ids]
    ideal = sorted(judgments.values(), reverse=True)[:k]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    idcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal))
    return {"relevance_recall": recall, "ndcg": dcg / idcg}


def score_run(hits_by_query, qrels, k=10):
    if not qrels:
        raise ValueError("Evaluation query set is empty")
    if set(hits_by_query) != set(qrels):
        raise ValueError("Retrieved queries must exactly match evaluation queries")
    per_query = {
        qid: score_query(hits_by_query[qid], judgments, k)
        for qid, judgments in qrels.items()
    }
    summary = {
        key: sum(row[key] for row in per_query.values()) / len(per_query)
        for key in ("relevance_recall", "ndcg")
    }
    return summary, per_query


def row_ids_to_document_ids(row_ids, corpus_ids):
    if any(row < 0 or row >= len(corpus_ids) for row in row_ids):
        raise ValueError("Search returned a missing or out-of-range row ID")
    ids = [corpus_ids[row] for row in row_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Search returned duplicate document IDs")
    return ids


def select_search_setting(rows, target):
    """Choose lowest validation latency among settings meeting ANN recall."""
    if not 0 < target <= 1:
        raise ValueError("Recall target must be in (0, 1]")
    eligible = [row for row in rows if row["ann_recall"] >= target]
    if not eligible:
        return None
    return min(eligible, key=lambda row: (row["mean_latency_ms"], row["effort"]))
