# Vector DB notes: FAISS vs Chroma

```
python compare_vectordbs.py
pytest
```

The companion project `rag-knowledge-assistant` added a pluggable `VectorStore` interface this
same day, with a brute-force NumPy store and an optional FAISS-backed one. FAISS is a library, not
a database: no server, no persistence model of its own, no metadata filtering - you bring the
vectors, it returns nearest neighbors. Chroma is the other end of that spectrum: a vector
*database*, with collections, metadata filtering, and a persistence layer, built on top of an
approximate index (HNSW) rather than FAISS's exhaustive flat search. This lab runs both, on the
same vectors, to see what that difference actually looks like rather than just naming it.

## Setup

Both libraries are handed the exact same precomputed, L2-normalised random vectors - neither
downloads an embedding model (Chroma's default embedding function would otherwise try to fetch one
over the network, which this sandbox cannot reach), so the comparison is about what each library
does with a vector it's given, not about embedding quality.

## Results (this sandbox, one run; re-run `compare_vectordbs.py` for current numbers)

500 random 32-dimensional vectors, query = vector 0, k=5:

| library | top-5 ids | query time (ms) |
|---|---|---|
| faiss | [0, 300, 109, 85, 489] | 0.031 |
| chroma | [0, 300, 109, 85, 489] | 3.569 |

What this shows:

- **Both find the exact same top-5 at this scale.** Chroma's HNSW index is approximate by
  construction, so this is not guaranteed in general - at a large enough corpus and a wide enough
  gap between the 5th and 6th nearest neighbor, HNSW can legitimately miss one that an exact search
  would find. At 500 vectors the approximation error here happens to be zero.
- **FAISS is roughly 100x faster per query in this run** - but that gap is mostly not "flat search
  vs. HNSW search"; it is the cost of everything Chroma does around the search that FAISS simply
  doesn't have: a client/collection abstraction, metadata storage, an on-disk-capable backend
  underneath even an in-memory client. FAISS's `IndexFlatIP` is deliberately the bare minimum -
  an array and a matrix multiply - so this gap narrows considerably once a workload actually needs
  what Chroma provides (filtering by metadata, persistence across restarts, a server to query from
  more than one process).
- **The actual decision this suggests:** if the only requirement is "find the nearest vectors to
  this one, in-process, as fast as possible," FAISS's flat index (or an approximate FAISS index at
  larger scale) is the simpler, faster choice with less to configure. If the requirement includes
  persistence, metadata filtering ("only chunks from this source document"), or being queried from
  a separate process, Chroma's overhead here is the cost of features FAISS does not provide at
  all, not wasted overhead - and `rag-knowledge-assistant`'s loaders already attach a `source`
  name to every chunk, which is exactly the kind of field a metadata filter would act on.
