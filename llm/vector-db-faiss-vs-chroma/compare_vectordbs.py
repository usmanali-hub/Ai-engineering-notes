"""Compares FAISS and Chroma on the same small set of vectors: API shape, exact-vs-approximate
behaviour, persistence model, and query speed.

Both libraries are given the SAME precomputed, L2-normalised random vectors (no embedding model is
downloaded by either - Chroma's default embedding function would otherwise try to fetch one over
the network, which this sandbox cannot do, so vectors are passed in directly at add time instead).
This keeps the comparison to what each library actually does with a vector it's handed, not how
good some particular embedding model is.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import chromadb
import faiss
import numpy as np


@dataclass(frozen=True)
class QueryResult:
    library: str
    ids: list[int]
    distances: list[float]
    seconds: float


def make_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, dim)).astype("float32")
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def query_faiss(vectors: np.ndarray, query: np.ndarray, k: int) -> QueryResult:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    start = time.perf_counter()
    scores, ids = index.search(query.reshape(1, -1), k)
    elapsed = time.perf_counter() - start
    return QueryResult("faiss", ids[0].tolist(), scores[0].tolist(), elapsed)


def query_chroma(vectors: np.ndarray, query: np.ndarray, k: int) -> QueryResult:
    client = chromadb.EphemeralClient()
    # A fresh collection name per call: EphemeralClient's in-process store persists collections
    # across calls within the same process, so a fixed name collides the second time this
    # function runs (e.g. once per test in the same pytest session).
    collection = client.create_collection(
        f"bench-{uuid.uuid4().hex}", metadata={"hnsw:space": "ip"}
    )
    collection.add(
        ids=[str(i) for i in range(len(vectors))], embeddings=vectors.tolist()
    )
    start = time.perf_counter()
    result = collection.query(query_embeddings=[query.tolist()], n_results=k)
    elapsed = time.perf_counter() - start
    ids = [int(i) for i in result["ids"][0]]
    raw_distances = result["distances"]
    distances = raw_distances[0] if raw_distances is not None else []
    return QueryResult("chroma", ids, distances, elapsed)


def compare(n: int, dim: int, k: int = 5) -> tuple[QueryResult, QueryResult]:
    vectors = make_vectors(n, dim)
    query = vectors[0]
    return query_faiss(vectors, query, k), query_chroma(vectors, query, k)


def format_comparison(results: tuple[QueryResult, QueryResult]) -> str:
    faiss_r, chroma_r = results
    lines = [
        "| library | top-5 ids | query time (ms) |",
        "|---|---|---|",
        f"| {faiss_r.library} | {faiss_r.ids} | {faiss_r.seconds * 1000:.3f} |",
        f"| {chroma_r.library} | {chroma_r.ids} | {chroma_r.seconds * 1000:.3f} |",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    results = compare(n=500, dim=32, k=5)
    print(format_comparison(results))
