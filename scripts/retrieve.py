"""
retrieve.py: shared retrieval helpers for PiPNN and HNSW.

embed_query embeds one question with a model's query prefix, matching the
pattern in check_gpu.py with normalize_embeddings set to True. search is a
thin wrapper so the same call works against a PiPNN index from pipnn_gpu.py
or an hnswlib.Index, always returning scores where higher means more similar.

Install only needed for the HNSW side:
    pip install hnswlib

Demo: python retrieve.py
"""
from __future__ import annotations

import numpy as np
import torch

from pipnn_gpu import PiPNN, make_config

try:
    import hnswlib
except ImportError:
    hnswlib = None


def embed_query(text: str, model, prefix: str) -> np.ndarray:
    """
    Embed one query string with the model's query prefix.

    model is an already loaded SentenceTransformer instance. Returns a
    1D float32 array, L2 normalized, the same convention check_gpu.py and
    compare_hnsw.py use so dot product equals cosine similarity.
    """
    with torch.inference_mode():
        vector = model.encode(prefix + text, normalize_embeddings=True, convert_to_numpy=True)
    return vector.astype(np.float32)


def search(index, query_vector, k: int = 10) -> list[tuple[int, float]]:
    """
    Run a top k search against either a PiPNN index or an hnswlib.Index.

    Returns a list of passage id and score pairs ordered best first. The
    passage id is the 0 based row id the index was built with, the same
    for both backends. Score always means similarity, higher is more
    similar. hnswlib's ip space reports distance as 1 minus dot product,
    so it is converted back with score equal to 1 minus distance to match
    PiPNN's own dot product score.
    """
    q = np.ascontiguousarray(query_vector, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    elif q.ndim != 2 or q.shape[0] != 1:
        raise ValueError("search() takes a single query vector, shape (dim,) or (1, dim)")

    if isinstance(index, PiPNN):
        ids, scores = index.search(q, k=k)
        return list(zip(ids[0].cpu().tolist(), scores[0].cpu().tolist()))

    if hnswlib is not None and isinstance(index, hnswlib.Index):
        labels, distances = index.knn_query(q, k=k)
        scores = (1.0 - distances[0]).tolist()
        return list(zip(labels[0].tolist(), scores))

    raise TypeError(f"Unsupported index type: {type(index)!r}; expected PiPNN or hnswlib.Index")


# demo
def _demo():
    """Synthetic self check for search: no network, no real dataset."""
    rng = np.random.default_rng(42)
    n, dim = 2000, 32
    X = rng.standard_normal((n, dim)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    query_vector = X[0]

    cfg = make_config(dim, n, device="cpu", seed=42)
    pipnn_index = PiPNN(cfg).build(X)
    pipnn_hits = search(pipnn_index, query_vector, k=5)
    print(f"PiPNN top 5: {pipnn_hits}")

    if hnswlib is None:
        print("hnswlib not installed: skipping the HNSW half (pip install hnswlib)")
        return

    hnsw_index = hnswlib.Index(space="ip", dim=dim)
    hnsw_index.init_index(max_elements=n, random_seed=42)
    hnsw_index.add_items(X, np.arange(n))
    hnsw_index.set_ef(50)
    hnsw_hits = search(hnsw_index, query_vector, k=5)
    print(f"HNSW top 5: {hnsw_hits}")


if __name__ == "__main__":
    _demo()
