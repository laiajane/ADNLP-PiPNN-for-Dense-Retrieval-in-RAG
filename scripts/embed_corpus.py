"""
embed_corpus.py: embed a corpus or query file for PiPNN and HNSW.

Reads a BEIR jsonl file or an MS MARCO style tsv file, embeds every row with
E5 small v2 or BGE base en v1.5, and writes the vectors as a npy file plus a
matching ids json file in the same row order. compare_hnsw.py reads the npy
file directly, and retrieve.py's search function returns row ids that map
back through the ids file to the original passage or query id.

Install:
    pip install sentence-transformers torch

Examples:
    python embed_corpus.py --input data/scifact/corpus.jsonl --output data/scifact/corpus_e5.npy --kind corpus --model e5
    python embed_corpus.py --input data/scifact/queries.jsonl --output data/scifact/queries_e5.npy --kind queries --model e5
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODELS = {
    "e5": ("intfloat/e5-small-v2", 384, "query: ", "passage: "),
    "bge": (
        "BAAI/bge-base-en-v1.5",
        768,
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
}


def get_model_settings(key: str) -> tuple[str, int, str, str]:
    """Return name, dimension, query prefix, and passage prefix for a model key."""
    return MODELS[key]


def read_id_and_text_from_tsv(path: str) -> tuple[list[str], list[str]]:
    """Read id and text pairs from a headerless tab separated file."""
    ids, texts = [], []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row_id, text = line.rstrip("\n").split("\t", 1)
            ids.append(row_id)
            texts.append(text)
    return ids, texts


def read_id_and_text_from_jsonl(path: str, kind: str) -> tuple[list[str], list[str]]:
    """Read id and text pairs from a BEIR jsonl corpus or queries file."""
    ids, texts = [], []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            ids.append(row["_id"])
            if kind == "corpus":
                title = row.get("title", "")
                text = row.get("text", "")
                texts.append(f"{title} {text}".strip() if title else text)
            else:
                texts.append(row.get("text", ""))
    return ids, texts


def read_id_and_text(path: str, kind: str) -> tuple[list[str], list[str]]:
    """Dispatch to the tsv or jsonl loader by file extension."""
    if path.endswith(".tsv"):
        return read_id_and_text_from_tsv(path)
    if path.endswith(".jsonl"):
        return read_id_and_text_from_jsonl(path, kind)
    raise ValueError(f"Unsupported input format: {path}, use .tsv or .jsonl")


def embed_all_texts(model, prefix: str, texts: list[str], batch_size: int) -> np.ndarray:
    """Embed texts in batches, normalized, same convention as check_gpu.py."""
    chunks = []
    start = time.perf_counter()
    for chunk_index, offset in enumerate(range(0, len(texts), batch_size)):
        batch = [prefix + text for text in texts[offset : offset + batch_size]]
        with torch.inference_mode():
            vectors = model.encode(
                batch,
                batch_size=len(batch),
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        chunks.append(vectors.astype(np.float32))
        done = offset + len(batch)
        if chunk_index % 10 == 0 or done == len(texts):
            elapsed = time.perf_counter() - start
            print(f"Embedded {done}/{len(texts)} rows, {elapsed:.1f}s elapsed", flush=True)
    return np.concatenate(chunks, axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--kind", required=True, choices=["corpus", "queries"])
    parser.add_argument("--model", required=True, choices=["e5", "bge"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.output.endswith(".npy"):
        raise ValueError("--output must end in .npy")

    name, dim, query_prefix, passage_prefix = get_model_settings(args.model)
    prefix = passage_prefix if args.kind == "corpus" else query_prefix

    print(f"Loading rows from {args.input}", flush=True)
    ids, texts = read_id_and_text(args.input, args.kind)
    if args.limit:
        ids, texts = ids[: args.limit], texts[: args.limit]
    print(f"Loaded {len(ids)} rows", flush=True)

    print(f"Loading {name}", flush=True)
    model = SentenceTransformer(name, device=args.device)

    vectors = embed_all_texts(model, prefix, texts, args.batch_size)
    if vectors.shape != (len(ids), dim):
        raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")

    np.save(args.output, vectors)
    ids_path = args.output[:-4] + "_ids.json"
    with open(ids_path, "w", encoding="utf-8") as stream:
        json.dump(ids, stream)

    print(f"Saved {vectors.shape} vectors to {args.output}", flush=True)
    print(f"Saved {len(ids)} ids to {ids_path}", flush=True)
    print("Embedding completed successfully.", flush=True)


if __name__ == "__main__":
    main()
