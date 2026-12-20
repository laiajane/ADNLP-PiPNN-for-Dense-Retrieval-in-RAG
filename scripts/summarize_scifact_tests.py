"""Audit SciFact test rankings against gold labels and aggregate graph seeds."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, default=Path("results/scifact_test"))
    parser.add_argument("--qrels", type=Path, default=Path("data/scifact/qrels/test.tsv"))
    parser.add_argument("--validation-root", type=Path, default=Path("results/search_sweep/scifact-validation-c24d4a0dd7bf4071a019f2e78ad4f2b0"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scifact_summary"))
    args = parser.parse_args()
    qrels = defaultdict(dict)
    with args.qrels.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            qid, pid = row["query-id"], row["corpus-id"]
            if pid in qrels[qid]:
                raise ValueError("Duplicate gold judgment")
            qrels[qid][pid] = int(row["score"])
    qrels_hash = hashlib.sha256(args.qrels.read_bytes()).hexdigest()
    if len(qrels) != 300:
        raise ValueError("Expected the full 300-claim SciFact test set")
    aggregates = defaultdict(list)
    seen = set()
    audit_runs = []
    common_inputs = {}
    metric_fields = ["ann_recall", "relevance_recall", "ndcg"]
    for folder in sorted(args.test_root.iterdir()):
        if not folder.is_dir():
            continue
        manifest = json.loads((folder / "manifest.json").read_text())
        settings = manifest["arguments"]
        model, seed = settings["model"], settings["seed"]
        if (model, seed) in seen or model not in ("e5", "bge") or seed not in (42, 43, 44):
            raise ValueError(f"Unexpected or duplicate model/seed in {folder}")
        seen.add((model, seed))
        if manifest["status"] != "completed" or settings["split"] != "test":
            raise ValueError(f"Incomplete or non-test run {folder}")
        if set(manifest["query_ids"]) != set(qrels) or len(manifest["query_ids"]) != 300:
            raise ValueError("Test query coverage differs from gold labels")
        if manifest["input_sha256"][settings["qrels"]] != qrels_hash:
            raise ValueError("Gold judgment hash differs from the experiment input")
        if (settings["k"], settings["beam_width"], settings["ef"], settings["M"], settings["ef_construction"], settings["threads"]) != (10, 32, 32, 32, 200, 2):
            raise ValueError("Unexpected frozen settings or CPU allocation")
        if manifest["corpus_size"] != 5183:
            raise ValueError("Unexpected corpus size")
        comparable = {key: value for key, value in manifest["input_sha256"].items()}
        if model in common_inputs and comparable != common_inputs[model]:
            raise ValueError("Input files changed across graph seeds")
        common_inputs[model] = comparable
        validation = json.loads((args.validation_root / model / "manifest.json").read_text())
        if set(qrels) & set(validation["query_ids"]):
            raise ValueError("Test and validation claims overlap")
        for key in (settings["corpus_embeddings"], settings["corpus_embeddings"][:-4] + "_ids.json"):
            if manifest["input_sha256"][key] != validation["input_sha256"][key]:
                raise ValueError("Corpus vectors/IDs changed after validation")

        rankings = defaultdict(dict)
        with (folder / "retrieved.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                method, qid = row["method"], row["query_id"]
                ids = row["document_ids"]
                if method not in ("Exact", "PiPNN", "HNSW") or qid not in qrels:
                    raise ValueError("Unknown method or query in rankings")
                if qid in rankings[method] or len(ids) != 10 or len(set(ids)) != 10:
                    raise ValueError("Duplicate query or invalid top-ten ranking")
                rankings[method][qid] = ids
        if set(rankings) != {"Exact", "PiPNN", "HNSW"}:
            raise ValueError("Missing retrieval method")
        saved_per_query = {}
        with (folder / "per_query.csv").open() as stream:
            for row in csv.DictReader(stream):
                key = (row["method"], row["query_id"])
                if key in saved_per_query:
                    raise ValueError("Duplicate per-query score")
                saved_per_query[key] = row
        if len(saved_per_query) != 900:
            raise ValueError("Expected 900 per-query rows")
        summaries = list(csv.DictReader((folder / "summary.csv").open()))
        if len(summaries) != 3 or {row["method"] for row in summaries} != set(rankings):
            raise ValueError("Expected one summary per retrieval method")
        for summary in summaries:
            method = summary["method"]
            if summary["model"] != model or int(summary["num_queries"]) != 300:
                raise ValueError("Summary model/query count mismatch")
            if set(rankings[method]) != set(qrels):
                raise ValueError("Rankings omit test queries")
            recalculated = defaultdict(list)
            for qid, labels in qrels.items():
                ids = rankings[method][qid]
                relevant = {pid for pid, relevance in labels.items() if relevance > 0}
                # Independently recalculate metrics from the saved rankings.
                recall = len(set(ids) & relevant) / len(relevant)
                dcg = sum(labels.get(pid, 0) / math.log2(rank + 2) for rank, pid in enumerate(ids))
                ideal = sum(value / math.log2(rank + 2) for rank, value in enumerate(sorted(labels.values(), reverse=True)[:10]))
                ann = len(set(ids) & set(rankings["Exact"][qid])) / 10
                values = dict(relevance_recall=recall, ndcg=dcg / ideal, ann_recall=ann)
                for field, value in values.items():
                    saved = float(saved_per_query[(method, qid)][field])
                    if not math.isclose(value, saved, abs_tol=1e-12, rel_tol=1e-12):
                        raise ValueError(f"Per-query {field} mismatch in {folder}, {method}, {qid}")
                    recalculated[field].append(value)
            for field in metric_fields:
                value = statistics.mean(recalculated[field])
                if not math.isclose(value, float(summary[field]), abs_tol=1e-12, rel_tol=1e-12):
                    raise ValueError(f"Aggregate {field} mismatch in {folder}")
            aggregates[(model, method)].append({field: float(summary[field]) for field in metric_fields + ["build_seconds"]})
        audit_runs.append(dict(path=str(folder), model=model, seed=seed, host=manifest["host"], gpu=manifest["gpu"]))
    if seen != {(model, seed) for model in ("e5", "bge") for seed in (42, 43, 44)}:
        raise ValueError("Expected all six model/seed runs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for (model, method), samples in sorted(aggregates.items()):
        row = dict(model=model, method=method, runs=3, test_queries=300)
        for field in metric_fields + ["build_seconds"]:
            row[field + "_mean"] = statistics.mean(sample[field] for sample in samples)
            row[field + "_sd"] = statistics.stdev(sample[field] for sample in samples)
        rows.append(row)
    with (args.output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    audit = dict(status="passed", runs=audit_runs, qrels_sha256=qrels_hash, verified_per_query_scores=16200, variability="Sample standard deviation across three graph seeds; not query-sampling uncertainty")
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    for row in rows:
        print(row)
    print("All six runs passed independent score and provenance checks.")


if __name__ == "__main__":
    main()
