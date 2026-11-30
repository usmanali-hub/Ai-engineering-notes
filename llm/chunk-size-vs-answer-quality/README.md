# Chunk size vs. answer quality

```
pytest
python chunking_experiment.py
```

A RAG pipeline's chunk size is usually picked once, by habit, and never revisited. This lab
isolates that one variable - holding the retrieval method fixed and sweeping only the chunk
window - using a minimal, from-scratch toy retriever and a six-sentence synthetic document, built
so the mechanism can be read in one file with no retrieval library installed.

## Toy result (this lab, synthetic document, two questions)

| size | overlap | chunks | hit rate |
|---|---|---|---|
| 6 | 0 | 16 | 0.00 |
| 10 | 2 | 12 | 0.00 |
| 20 | 5 | 6 | 0.50 |
| 93 | 0 | 1 | 1.00 |

What this shows: a chunk window narrower than the sentence that answers a question splits that
sentence across two chunks, and neither half scores well enough against the query to be the
top-ranked chunk - both tiny-window settings here score zero. The last row (one chunk = the whole
document) trivially scores 1.0 because there is nowhere else for the answer to be; that is not a
real-world setting (a real corpus has many documents, not one chunk holding everything), it is
included to make the floor-and-ceiling shape of the curve visible in a six-sentence toy.

## The real version of this experiment

This lab's companion project, `rag-knowledge-assistant`, ran the full-scale version: its own
20-document corpus, 50 labelled questions, and a real hybrid BM25 + dense retriever, swept across
five chunk sizes from 20 to 320 words (see that repo's README, "Chunk size vs. answer quality"
section). The shape of the result matched this toy's: quality is worst at the smallest chunk size
(0.840 recall@3 at 20 words), rises through the repo's existing default of 80 words (0.920, the
best measured), and then flattens rather than keeps improving once chunks are already big enough
to hold a whole passage (0.900 at both 160 and 320 words) - the same "too small breaks it, past a
point bigger buys nothing" curve this lab's synthetic document shows in miniature, on a real
retriever and real questions instead of a six-sentence toy.

## Why a toy instead of importing the real project

This repo (`ai-engineering-notes`) and `rag-knowledge-assistant` are separate GitHub repositories,
each with its own CI that checks out only itself - a test here cannot depend on the other repo's
code being present, so this lab reimplements the same minimal mechanism (sliding-window chunking,
a simple relevance score, "does the top chunk contain the answer") from scratch rather than
importing it, and keeps the real numbers as a cited, external result rather than a dependency.
