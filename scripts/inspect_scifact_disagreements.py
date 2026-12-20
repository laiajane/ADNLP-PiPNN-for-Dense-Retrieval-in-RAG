"""
inspect_scifact_disagreements.py: qualitative SciFact disagreement study.

Builds the same PiPNN and HNSW indexes evaluate_scifact.py builds, finds
every SciFact test query where only one index retrieves a relevant passage
in its top k, samples a fixed seeded subset of those queries, and asks
SmolLM2 1.7B Instruct to answer each one twice, once grounded in PiPNN's
retrieved passages and once grounded in HNSW's. The transformers version
pinned on the HPC GPU environment may predate SmolLM2, upgrade with pip
install if loading fails.

Install:
    pip install hnswlib

Example:
    python inspect_scifact_disagreements.py --model e5
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random

import hnswlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def load_passage_texts(path: str) -> dict[str, str]:
    """Read corpus.jsonl into an id to display text map, same join as embed_corpus.py."""
    texts = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            title = row.get("title", "")
            text = row.get("text", "")
            texts[row["_id"]] = f"{title} {text}".strip() if title else text
    return texts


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


def build_question_prompt(tokenizer, query_text: str, passages: list[str]) -> str:
    """Build a short context and question prompt, using the chat template when available."""
    context = "\n".join(f"Passage {i}: {text}" for i, text in enumerate(passages, start=1))
    user_message = f"Context:\n{context}\n\nQuestion: {query_text}\nAnswer:"
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return user_message


def load_language_model(model_name: str, device: str):
    """Load the SmolLM2 tokenizer and model, with a clear message if loading fails."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )
    except Exception as error:
        raise SystemExit(
            f"Could not load {model_name}: {error}. Try pip install --upgrade transformers."
        ) from error
    model.to(device)
    model.eval()
    return tokenizer, model


def generate_llm_answer(model, tokenizer, prompt: str, max_new_tokens: int, device: str) -> str:
    """Generate one deterministic answer and decode only the new tokens."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["e5", "bge"])
    parser.add_argument("--corpus-embeddings", default=None)
    parser.add_argument("--corpus-jsonl", default="data/scifact/corpus.jsonl")
    parser.add_argument("--queries", default="data/scifact/queries.jsonl")
    parser.add_argument("--qrels", default="data/scifact/qrels/test.tsv")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--M", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=200)
    parser.add_argument("--ef", type=int, default=200)
    parser.add_argument("--sample-size", type=int, default=25)
    parser.add_argument("--llm-model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", default="scripts/inspect_scifact_disagreements.json")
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
    print(f"Searching {len(test_query_ids)} test queries", flush=True)

    print(f"Loading {name}", flush=True)
    embedder = SentenceTransformer(name, device=args.device)

    records = {}
    for qid in test_query_ids:
        vector = embed_query(queries[qid], embedder, query_prefix)
        pipnn_rows = search(pipnn_index, vector, k=args.k)
        hnsw_rows = search(hnsw_index, vector, k=args.k)
        relevant = {pid for pid, score in qrels[qid].items() if score > 0}
        pipnn_ids = [corpus_ids[row_id] for row_id, _ in pipnn_rows]
        hnsw_ids = [corpus_ids[row_id] for row_id, _ in hnsw_rows]
        records[qid] = dict(
            relevant=sorted(relevant),
            pipnn=[(corpus_ids[row_id], score) for row_id, score in pipnn_rows],
            hnsw=[(corpus_ids[row_id], score) for row_id, score in hnsw_rows],
            hit_pipnn=bool(relevant & set(pipnn_ids)),
            hit_hnsw=bool(relevant & set(hnsw_ids)),
        )

    del embedder
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()

    disagreements = sorted(qid for qid, row in records.items() if row["hit_pipnn"] != row["hit_hnsw"])
    print(f"Found {len(disagreements)} disagreements", flush=True)
    sample_size = min(args.sample_size, len(disagreements))
    sampled = sorted(random.Random(args.seed).sample(disagreements, sample_size))
    print(f"Sampled {len(sampled)} queries with seed {args.seed}", flush=True)

    print(f"Loading passage text from {args.corpus_jsonl}", flush=True)
    passage_text = load_passage_texts(args.corpus_jsonl)

    print(f"Loading {args.llm_model}", flush=True)
    tokenizer, llm = load_language_model(args.llm_model, args.device)

    output_records = []
    for qid in sampled:
        row = records[qid]
        pipnn_passages = [passage_text.get(pid, "") for pid, _ in row["pipnn"]]
        hnsw_passages = [passage_text.get(pid, "") for pid, _ in row["hnsw"]]
        pipnn_prompt = build_question_prompt(tokenizer, queries[qid], pipnn_passages)
        hnsw_prompt = build_question_prompt(tokenizer, queries[qid], hnsw_passages)
        pipnn_answer = generate_llm_answer(llm, tokenizer, pipnn_prompt, args.max_new_tokens, args.device)
        hnsw_answer = generate_llm_answer(llm, tokenizer, hnsw_prompt, args.max_new_tokens, args.device)
        output_records.append(dict(
            query_id=qid,
            query_text=queries[qid],
            relevant_passage_ids=row["relevant"],
            pipnn=dict(
                hit=row["hit_pipnn"],
                passages=[dict(passage_id=pid, score=score, text=passage_text.get(pid, ""))
                          for pid, score in row["pipnn"]],
                answer=pipnn_answer,
            ),
            hnsw=dict(
                hit=row["hit_hnsw"],
                passages=[dict(passage_id=pid, score=score, text=passage_text.get(pid, ""))
                          for pid, score in row["hnsw"]],
                answer=hnsw_answer,
            ),
            which_found_relevant="pipnn" if row["hit_pipnn"] else "hnsw",
        ))
        print(f"Generated answers for query {qid}", flush=True)

    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(
            dict(
                model=args.model,
                k=args.k,
                seed=args.seed,
                sample_size=len(output_records),
                llm_model=args.llm_model,
                records=output_records,
            ),
            stream,
            indent=2,
        )

    print(f"Results saved to {args.output}", flush=True)
    print("Disagreement inspection completed successfully.", flush=True)


if __name__ == "__main__":
    main()
