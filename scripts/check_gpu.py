"""Check GPU access and both retrieval embedding models on example text."""

import gc

import torch
from sentence_transformers import SentenceTransformer


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access a CUDA GPU in this job")
    torch.set_num_threads(2)
    print(f"PyTorch: {torch.__version__}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    models = [
        ("intfloat/e5-small-v2", 384, "query: ", "passage: "),
        (
            "BAAI/bge-base-en-v1.5",
            768,
            "Represent this sentence for searching relevant passages: ",
            "",
        ),
    ]
    for name, dimension, query_prefix, passage_prefix in models:
        print(f"Loading {name}", flush=True)
        model = SentenceTransformer(name, device="cuda")
        texts = [
            query_prefix + "What is a fixed-rate mortgage?",
            passage_prefix + "A fixed-rate mortgage has a constant interest rate.",
            passage_prefix + "Bees pollinate flowers.",
        ]
        with torch.inference_mode():
            vectors = model.encode(
                texts,
                batch_size=3,
                normalize_embeddings=True,
                convert_to_tensor=True,
            )
        if vectors.device.type != "cuda":
            raise RuntimeError(f"{name} did not return GPU tensors")
        if tuple(vectors.shape) != (3, dimension):
            raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")
        if not torch.isfinite(vectors).all().item():
            raise RuntimeError("Embeddings contain non-finite values")
        norms = torch.linalg.vector_norm(vectors, dim=1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4):
            raise RuntimeError("Embeddings are not normalized")
        scores = (vectors[0] @ vectors[1:].T).tolist()
        print(f"PASS {name}: shape={tuple(vectors.shape)}, device={vectors.device}", flush=True)
        print(f"Example similarities (mortgage, bees): {scores}", flush=True)
        del vectors, norms, model
        gc.collect()
        torch.cuda.empty_cache()
    print("GPU and both embedder checks completed successfully.", flush=True)


if __name__ == "__main__":
    main()
