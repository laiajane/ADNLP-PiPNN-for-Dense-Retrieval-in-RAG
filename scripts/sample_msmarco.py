"""Create reproducible TSV subsets from the official MS MARCO archives."""

import argparse
import json
import random
import tarfile
import tempfile
from pathlib import Path


def archive_rows(path, member_name):
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.isfile() and Path(member.name).name == member_name:
                with archive.extractfile(member) as stream:
                    for line in stream:
                        yield line.decode("utf-8").rstrip("\r\n")
                return
    raise ValueError(f"Missing {member_name} in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/msmarco"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/msmarco/samples"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Samples already exist: {args.output_dir}")

    judgments = []
    with (args.data_dir / "qrels.dev.tsv").open() as stream:
        for line in stream:
            query_id, iteration, passage_id, relevance = line.split()
            judgments.append((query_id, iteration, passage_id, relevance))
    query_ids = {row[0] for row in judgments}
    required_ids = {row[2] for row in judgments}
    sizes = [100_000, 500_000, 1_000_000]
    if len(required_ids) > sizes[0]:
        raise ValueError("Judged passages do not fit in the smallest scaling set")

    queries = {}
    for line in archive_rows(args.data_dir / "queries.tar.gz", "queries.dev.tsv"):
        query_id, text = line.split("\t", 1)
        if query_id in query_ids:
            queries[query_id] = text
    if set(queries) != query_ids:
        raise ValueError("Some judged queries are missing from queries.dev.tsv")

    rng = random.Random(args.seed)
    capacity = sizes[-1] - len(required_ids)
    reservoir = []
    required = {}
    candidates_seen = 0
    corpus_count = 0
    for line in archive_rows(args.data_dir / "collection.tar.gz", "collection.tsv"):
        passage_id, text = line.split("\t", 1)
        corpus_count += 1
        if passage_id in required_ids:
            required[passage_id] = text
        else:
            candidates_seen += 1
            if len(reservoir) < capacity:
                reservoir.append((passage_id, text))
            else:
                position = rng.randrange(candidates_seen)
                if position < capacity:
                    reservoir[position] = (passage_id, text)
        if corpus_count % 1_000_000 == 0:
            print(f"Read {corpus_count:,} passages", flush=True)
    if corpus_count != 8_841_823 or set(required) != required_ids:
        raise ValueError("Unexpected corpus size or missing judged passages")
    rng.shuffle(reservoir)
    passages = sorted(required.items()) + reservoir
    if len(passages) != sizes[-1]:
        raise ValueError("Insufficient passages for requested samples")

    # Debug questions are a fixed subset of the scaling questions.
    debug_rng = random.Random(args.seed)
    debug_query_ids = set(debug_rng.sample(sorted(query_ids), min(100, len(query_ids))))
    debug_judgments = [row for row in judgments if row[0] in debug_query_ids]
    debug_passage_ids = {row[2] for row in debug_judgments}
    if len(debug_passage_ids) > 500:
        raise ValueError("Debug query judgments exceed the 500-passage budget")
    debug_passages = [(pid, required[pid]) for pid in sorted(debug_passage_ids)]
    for passage in passages:
        if len(debug_passages) == 500:
            break
        if passage[0] not in debug_passage_ids:
            debug_passages.append(passage)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="samples-incomplete-", dir=args.output_dir.parent))

    def write_sample(name, rows, selected_query_ids, selected_judgments):
        destination = staging / name
        destination.mkdir()
        ids = {pid for pid, _ in rows}
        if len(ids) != len(rows):
            raise ValueError(f"Duplicate passages in {name}")
        if any(row[2] not in ids for row in selected_judgments):
            raise ValueError(f"Missing judged passages in {name}")
        with (destination / "collection.tsv").open("w") as stream:
            for pid, text in rows:
                stream.write(f"{pid}\t{text}\n")
        with (destination / "queries.tsv").open("w") as stream:
            for qid in sorted(selected_query_ids):
                stream.write(f"{qid}\t{queries[qid]}\n")
        with (destination / "qrels.tsv").open("w") as stream:
            for row in selected_judgments:
                stream.write("\t".join(row) + "\n")
        print(f"Created {name}: {len(rows):,} passages, {len(selected_query_ids):,} queries", flush=True)

    write_sample("debug_500", debug_passages, debug_query_ids, debug_judgments)
    for size in sizes:
        write_sample(str(size), passages[:size], query_ids, judgments)
    metadata = {
        "seed": args.seed,
        "source_passages": corpus_count,
        "scaling_sizes": sizes,
        "scaling_query_count": len(query_ids),
        "judged_passage_count": len(required_ids),
        "debug_query_count": len(debug_query_ids),
        "selection": "All dev-judged passages plus reservoir-sampled remaining passages. Scaling samples are nested prefixes. Debug is contained in 100K.",
        "formats": {"collection.tsv": "passage_id TAB text", "queries.tsv": "query_id TAB text", "qrels.tsv": "query_id TAB iteration TAB passage_id TAB relevance"},
        "evaluation": "Queries are from the original development split. Reserve separate tuning queries before evaluation. These are custom subsets, not full-corpus benchmark scores.",
    }
    (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    staging.rename(args.output_dir)
    print(f"Sampling completed: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
