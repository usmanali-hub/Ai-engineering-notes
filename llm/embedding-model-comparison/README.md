# Embedding Model Comparison: Dense vs Sparse Representations

```bash
python compare_embeddings.py
pytest test_compare_embeddings.py
```

When building a Retrieval-Augmented Generation (RAG) system, the choice of embedding model and vector representation dictates how user questions match document chunks. This lab compares three fundamental embedding strategies:

1. **Sparse Feature Hashing**: Projects tokens directly into signed buckets using deterministic hashing. Requires zero training, runs statelessly, and handles out-of-vocabulary terms without index rebuilds, but cannot bridge semantic gaps (lexical synonyms).
2. **Dense Semantic Embeddings (LSA / SVD)**: Captures latent term co-occurrence across documents by projecting TF-IDF frequencies into a lower-dimensional continuous manifold. Maps distinct words that occur in similar contexts to adjacent vector regions.
3. **Dense Pretrained / Neural Representation**: Models continuous semantic geometry (similar to modern transformer embeddings such as `all-MiniLM-L6-v2` or `text-embedding-3-small`), preserving directional alignment between paraphrases and topical clusters.

## Benchmark Results

Evaluated across semantic textual similarity (Spearman rank correlation), positive paraphrase margin (average cosine similarity of true paraphrases minus unrelated negatives), retrieval Recall@1, and per-query inference latency:

| model / strategy | dim | sts correlation | paraphrase margin | recall@1 | latency (ms) |
|---|---|---|---|---|---|
| Sparse Feature Hashing | 256 | +0.036 | -0.011 | 0.50 | 0.009 |
| Dense Semantic (LSA) | 5 | +0.714 | +0.988 | 0.50 | 0.011 |
| Dense Neural Simulator | 64 | +0.750 | +0.453 | 0.25 | 0.041 |

## Key Findings

- **Lexical Overlap vs Semantic Understanding**: Sparse feature hashing achieves near-zero STS correlation (+0.036) because questions phrased with synonyms ("network hiccups" vs "connection failures") share zero hash buckets. It functions effectively as a keyword matcher rather than a semantic retriever.
- **Dimensionality and Separation**: Dense semantic representations (LSA) achieve high STS correlation (+0.714) and strong paraphrase separation (+0.988) in only 5 to 16 dimensions by capturing document-level co-occurrence.
- **Latency Tradeoff**: Sparse hashing is the fastest per query (~9 µs), while dense matrix projection scales with dimension.
- **Why Hybrid Retrieval Wins**: Because sparse methods excel at exact keyword lookups (identifiers, error codes, product names) and dense models excel at conceptual matching, hybrid retrieval (combining BM25/sparse with dense vectors via Reciprocal Rank Fusion) delivers the best empirical retrieval accuracy.
