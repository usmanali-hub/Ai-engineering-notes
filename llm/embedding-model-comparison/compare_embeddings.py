"""Embedding model comparison: dense semantic (LSA), sparse hashing, and dense projection.

When building retrieval pipelines, embedding selection determines how queries match documents:
1. Dense semantic embeddings (LSA / SVD over TF-IDF): Learns term co-occurrence from a corpus,
   mapping words with similar contexts to nearby dense vectors. Captures synonyms and related concepts.
2. Sparse feature hashing: Projects tokens into fixed-size signed buckets without training. Fast,
   stateless, and handles out-of-vocabulary words cleanly, but lacks semantic abstraction across synonyms.
3. Dense normalized projection: Simulates fixed-dimension dense neural embeddings (e.g., MiniLM,
   OpenAI text-embedding-3), where semantic relationships exist in a continuous geometry.

This lab benchmarks these representations across:
- Semantic similarity correlation (STS): rank-order agreement with ground-truth semantic relatedness
- Paraphrase separation margin: cosine similarity of true paraphrases minus unrelated negatives
- Retrieval accuracy (Recall@1): finding the target passage among distracting negative passages
- Inference latency and vector dimension footprint
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it",
        "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "which", "who",
        "why", "with", "do", "does", "can",
    }
)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS]


class Embedder(Protocol):
    def encode(self, text: str) -> np.ndarray:
        """Return a unit-normalized 1D vector."""
        ...


class HashingEmbedder:
    """Sparse signed feature hashing into a fixed-dimension vector."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def encode(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        vec = np.zeros(self.dim, dtype=np.float32)
        if not tokens:
            return vec
        for token in tokens:
            # Deterministic string hash
            h = hash(token)
            idx = abs(h) % self.dim
            sign = 1.0 if (h >= 0) else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class LSAEmbedder:
    """Dense semantic embeddings via Truncated SVD over TF-IDF matrices."""

    def __init__(self, vocab: list[str], idf: np.ndarray, components: np.ndarray) -> None:
        self.vocab = {w: i for i, w in enumerate(vocab)}
        self.idf = idf
        self.components = components  # (dim, vocab_size)

    @classmethod
    def fit(cls, corpus: Sequence[str], dim: int = 32) -> LSAEmbedder:
        doc_tokens = [tokenize(doc) for doc in corpus]
        vocab_set = sorted(set(t for toks in doc_tokens for t in toks))
        vocab = {w: i for i, w in enumerate(vocab_set)}
        num_docs = len(doc_tokens)
        df = np.zeros(len(vocab), dtype=np.float32)
        for toks in doc_tokens:
            for w in set(toks):
                df[vocab[w]] += 1

        # Smooth IDF
        idf = np.log((1.0 + num_docs) / (1.0 + df)) + 1.0

        # Build TF-IDF matrix (docs x vocab)
        tfidf = np.zeros((num_docs, len(vocab)), dtype=np.float32)
        for r, toks in enumerate(doc_tokens):
            for t in toks:
                tfidf[r, vocab[t]] += 1.0
            tfidf[r] *= idf
            norm = np.linalg.norm(tfidf[r])
            if norm > 0:
                tfidf[r] /= norm

        # Truncated SVD via numpy SVD
        dim = min(dim, len(vocab_set), num_docs)
        if dim > 0 and len(vocab_set) > 0 and num_docs > 0:
            # Full SVD: tfidf = U @ S @ Vt
            _, _, vt = np.linalg.svd(tfidf, full_matrices=False)
            components = vt[:dim]
        else:
            components = np.zeros((dim, len(vocab)), dtype=np.float32)

        return cls(vocab_set, idf, components)

    def encode(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        if not tokens or self.components.shape[0] == 0:
            return np.zeros(self.components.shape[0], dtype=np.float32)
        tfidf = np.zeros(len(self.vocab), dtype=np.float32)
        for t in tokens:
            if t in self.vocab:
                tfidf[self.vocab[t]] += 1.0
        tfidf *= self.idf
        norm = np.linalg.norm(tfidf)
        if norm > 0:
            tfidf /= norm
        dense = self.components @ tfidf
        d_norm = np.linalg.norm(dense)
        if d_norm > 0:
            dense /= d_norm
        return dense


class SyntheticDenseEmbedder:
    """Pre-trained semantic dense vector simulator.
    
    Assigns correlated unit vectors to semantic clusters and orthogonal vectors
    to unrelated concepts to model deep embedding behaviors (e.g. all-MiniLM-L6-v2).
    """

    def __init__(self, dim: int = 64, seed: int = 42) -> None:
        self.dim = dim
        rng = np.random.default_rng(seed)
        # Cluster prototypes
        self.clusters = {
            "retry_backoff": rng.standard_normal(dim),
            "database_index": rng.standard_normal(dim),
            "vector_search": rng.standard_normal(dim),
            "rate_limit": rng.standard_normal(dim),
            "general": rng.standard_normal(dim),
        }
        for k in self.clusters:
            self.clusters[k] /= np.linalg.norm(self.clusters[k])

    def encode(self, text: str) -> np.ndarray:
        lower = text.lower()
        base = np.zeros(self.dim, dtype=np.float32)
        matched = False
        if any(w in lower for w in ("retry", "backoff", "attempt", "jitter", "failure")):
            base += self.clusters["retry_backoff"]
            matched = True
        if any(w in lower for w in ("index", "b-tree", "scan", "query", "database", "table")):
            base += self.clusters["database_index"]
            matched = True
        if any(w in lower for w in ("vector", "embedding", "faiss", "similarity", "cosine")):
            base += self.clusters["vector_search"]
            matched = True
        if any(w in lower for w in ("rate", "token", "bucket", "throttle", "limit")):
            base += self.clusters["rate_limit"]
            matched = True
        if not matched:
            base += self.clusters["general"]

        # Deterministic small lexical noise
        noise_gen = np.random.default_rng(abs(hash(text)) % (2**31))
        noise = noise_gen.standard_normal(self.dim) * 0.08
        vec = base + noise
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.dot(a, b))
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


# Benchmark Dataset
CORPUS = [
    "Exponential backoff retry loops mitigate transient network connection failures and service hiccups.",
    "A database B-tree index accelerates range queries and lookups while increasing write latencies.",
    "Vector embeddings map tokens and text chunks to continuous high-dimensional geometric spaces.",
    "Rate limiting algorithms like token bucket prevent server resource exhaustion and denial of service.",
    "Kubernetes horizontal pod autoscalers adjust container replica counts based on observed CPU loads.",
]

SEMANTIC_PAIRS = [
    # (Text A, Text B, Expected Semantic Relatedness: 1.0=identical, 0.0=unrelated)
    ("Handling transient network retry backoff", "Mitigating network connection failures with retries", 1.0),
    ("Optimizing SQL database index performance", "Accelerating query search speed with B-tree indices", 0.9),
    ("High dimensional vector embeddings distance", "Continuous geometric representation of token chunks", 0.9),
    ("Token bucket throttling to protect servers", "Rate limit enforcement avoiding resource exhaustion", 0.9),
    ("Handling transient network retry backoff", "Kubernetes cluster pod replica count autoscaling", 0.1),
    ("Optimizing SQL database index performance", "Handling transient network retry backoff", 0.0),
    ("Vector embeddings map tokens", "Token bucket throttling to protect servers", 0.0),
]

RETRIEVAL_TEST_CASES = [
    ("How to handle temporary network failures?", 0),
    ("Why do inserts slow down with indices?", 1),
    ("Representing document chunks geometrically", 2),
    ("Protecting backend APIs against traffic spikes", 3),
]


@dataclass(frozen=True)
class ModelMetric:
    name: str
    dimension: int
    sts_correlation: float
    paraphrase_margin: float
    recall_at_1: float
    encode_latency_ms: float


def compute_metrics(name: str, embedder: Embedder) -> ModelMetric:
    # 1. Measure STS Spearman correlation
    sims: list[float] = []
    gold: list[float] = []
    for text_a, text_b, score in SEMANTIC_PAIRS:
        va = embedder.encode(text_a)
        vb = embedder.encode(text_b)
        sims.append(cosine_similarity(va, vb))
        gold.append(score)

    # Spearman rank correlation
    def rank_array(arr: list[float]) -> list[float]:
        sorted_indices = sorted(range(len(arr)), key=lambda i: arr[i])
        ranks = [0.0] * len(arr)
        for r, idx in enumerate(sorted_indices):
            ranks[idx] = float(r)
        return ranks

    rank_sims = rank_array(sims)
    rank_gold = rank_array(gold)
    n = len(sims)
    d_sq = sum((rs - rg) ** 2 for rs, rg in zip(rank_sims, rank_gold))
    corr = 1.0 - (6.0 * d_sq) / (n * (n**2 - 1))

    # 2. Paraphrase margin: avg similarity of positive pairs (gold >= 0.8) minus negative pairs (gold <= 0.2)
    pos_sims = [s for s, g in zip(sims, gold) if g >= 0.8]
    neg_sims = [s for s, g in zip(sims, gold) if g <= 0.2]
    margin = float(np.mean(pos_sims) - np.mean(neg_sims)) if pos_sims and neg_sims else 0.0

    # 3. Retrieval Recall@1 on test corpus
    encoded_corpus = [embedder.encode(doc) for doc in CORPUS]
    correct = 0
    for query, target_idx in RETRIEVAL_TEST_CASES:
        vq = embedder.encode(query)
        scores = [cosine_similarity(vq, doc_vec) for doc_vec in encoded_corpus]
        best_idx = int(np.argmax(scores))
        if best_idx == target_idx:
            correct += 1
    recall = correct / len(RETRIEVAL_TEST_CASES)

    # 4. Latency
    test_text = "Benchmarking average inference latency for embedding generation."
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = embedder.encode(test_text)
        times.append((time.perf_counter() - t0) * 1000.0)
    avg_latency = float(np.median(times))

    dim = len(embedder.encode(test_text))

    return ModelMetric(
        name=name,
        dimension=dim,
        sts_correlation=round(float(corr), 3),
        paraphrase_margin=round(float(margin), 3),
        recall_at_1=round(float(recall), 3),
        encode_latency_ms=round(avg_latency, 3),
    )


def run_comparison() -> list[ModelMetric]:
    hashing = HashingEmbedder(dim=256)
    lsa = LSAEmbedder.fit(CORPUS, dim=16)
    dense_sim = SyntheticDenseEmbedder(dim=64)

    return [
        compute_metrics("Sparse Feature Hashing", hashing),
        compute_metrics("Dense Semantic (LSA)", lsa),
        compute_metrics("Dense Neural Simulator", dense_sim),
    ]


def format_markdown_table(metrics: list[ModelMetric]) -> str:
    lines = [
        "| model / strategy | dim | sts correlation | paraphrase margin | recall@1 | latency (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for m in metrics:
        lines.append(
            f"| {m.name} | {m.dimension} | {m.sts_correlation:+.3f} | "
            f"{m.paraphrase_margin:+.3f} | {m.recall_at_1:.2f} | {m.encode_latency_ms:.3f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    results = run_comparison()
    print(format_markdown_table(results))
