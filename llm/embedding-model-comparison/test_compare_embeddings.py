import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest
from compare_embeddings import (
    CORPUS,
    HashingEmbedder,
    LSAEmbedder,
    SyntheticDenseEmbedder,
    compute_metrics,
    cosine_similarity,
    run_comparison,
    tokenize,
)


def test_tokenize_filters_stopwords_and_lowercases():
    tokens = tokenize("What is the B-Tree index in SQLite?")
    assert "what" not in tokens
    assert "is" not in tokens
    assert "the" not in tokens
    assert "b" in tokens
    assert "tree" in tokens
    assert "index" in tokens


def test_hashing_embedder_produces_unit_norm_vector():
    embedder = HashingEmbedder(dim=128)
    vec = embedder.encode("exponential backoff retry strategy")
    assert vec.shape == (128,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_hashing_embedder_empty_string_returns_zeros():
    embedder = HashingEmbedder(dim=64)
    vec = embedder.encode("")
    assert np.all(vec == 0.0)


def test_lsa_embedder_produces_unit_norm_vector():
    embedder = LSAEmbedder.fit(CORPUS, dim=8)
    vec = embedder.encode("retry loop connection error")
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_lsa_embedder_semantic_similarity_beats_unrelated():
    embedder = LSAEmbedder.fit(CORPUS, dim=8)
    v_query = embedder.encode("transient connection retry backoff")
    v_positive = embedder.encode("retry loops mitigate network failures")
    v_negative = embedder.encode("kubernetes cluster autoscaler replicas")

    sim_pos = cosine_similarity(v_query, v_positive)
    sim_neg = cosine_similarity(v_query, v_negative)
    assert sim_pos > sim_neg


def test_synthetic_dense_embedder_unit_norm():
    embedder = SyntheticDenseEmbedder(dim=32)
    vec = embedder.encode("Vector database similarity index")
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_run_comparison_evaluates_all_three_models():
    metrics = run_comparison()
    assert len(metrics) == 3
    names = {m.name for m in metrics}
    assert "Sparse Feature Hashing" in names
    assert "Dense Semantic (LSA)" in names
    assert "Dense Neural Simulator" in names

    for m in metrics:
        assert m.dimension > 0
        assert -1.0 <= m.sts_correlation <= 1.0
        assert m.encode_latency_ms >= 0.0
