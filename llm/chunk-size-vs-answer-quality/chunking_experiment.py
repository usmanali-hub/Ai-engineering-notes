"""A small, self-contained version of the chunk-size-vs-quality question: does the chunk window
size change whether a simple retriever finds the passage that actually answers a question?

This lab's companion project, rag-knowledge-assistant, ran the real version of this experiment
against its own 20-document corpus and full hybrid BM25/dense retriever (see that repo's README,
"Chunk size vs. answer quality" section, for the production-scale numbers and findings). This
module is not that experiment - it has no dependency on that repo - it is a minimal, from-scratch
reconstruction of the same mechanism using a tiny synthetic corpus and a plain keyword-overlap
retriever, built so the core idea (a chunk window too small splits an answer across chunks; too
large dilutes a chunk's relevance score) can be run, read, and tested in one file with nothing
else installed.
"""

from __future__ import annotations

from dataclasses import dataclass

# A tiny synthetic "document": a handful of sentences, each about a different topic, deliberately
# ordered so that two sentences about the SAME topic are not next to each other - a passage whose
# answer spans two adjacent sentences would be an easier case than this.
DOCUMENT = (
    "The database uses a B-tree index to speed up range queries. "
    "Water boils at a lower temperature at high altitude because air pressure is lower. "
    "A retry loop should always have a maximum attempt count, or a persistent failure runs forever. "
    "The company's fiscal year starts in April rather than January. "
    "An index speeds up reads but slows down writes, because every insert must update it too. "
    "The committee meets on the first Tuesday of every month. "
    "A loop with no maximum attempt count will retry a request that can never succeed, forever."
)

QUESTIONS = [
    (
        "what does a database index do to writes",
        "An index speeds up reads but slows down writes",
    ),
    (
        "what happens with no retry limit",
        "will retry a request that can never succeed, forever",
    ),
]


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str


def chunk_by_words(text: str, size: int, overlap: int) -> list[Chunk]:
    """The same sliding-window scheme as rag-knowledge-assistant's ``text.chunk_words``: windows
    of ``size`` words sharing ``overlap`` words with their neighbor, so a passage straddling a
    boundary still has a chance to be wholly inside at least one chunk."""
    words = text.split()
    step = size - overlap
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + size]
        chunks.append(Chunk(i, " ".join(window)))
        if start + size >= len(words):
            break
    return chunks


def keyword_overlap_score(query: str, chunk_text: str) -> int:
    """How many of the query's words appear in the chunk - the simplest possible retriever,
    standing in for BM25/dense search so this lab needs no retrieval library at all."""
    query_words = set(query.lower().split())
    chunk_words = set(chunk_text.lower().split())
    return len(query_words & chunk_words)


def best_chunk_contains_answer(
    chunks: list[Chunk], question: str, answer_fragment: str
) -> bool:
    """Does the single top-scoring chunk for ``question`` actually contain ``answer_fragment``?

    This is recall@1 on one question - the strictest, simplest version of the same question
    rag-knowledge-assistant's evaluate.py asks across 50 questions at k=3.
    """
    ranked = sorted(
        chunks, key=lambda c: keyword_overlap_score(question, c.text), reverse=True
    )
    return answer_fragment in ranked[0].text


def sweep(settings: list[tuple[int, int]]) -> list[dict[str, int | float]]:
    rows: list[dict[str, int | float]] = []
    for size, overlap in settings:
        chunks = chunk_by_words(DOCUMENT, size, overlap)
        hits = sum(
            best_chunk_contains_answer(chunks, question, answer)
            for question, answer in QUESTIONS
        )
        rows.append(
            {
                "size": size,
                "overlap": overlap,
                "num_chunks": len(chunks),
                "hit_rate": hits / len(QUESTIONS),
            }
        )
    return rows


def format_table(rows: list[dict[str, int | float]]) -> str:
    lines = ["| size | overlap | chunks | hit rate |", "|---|---|---|---|"]
    for row in rows:
        lines.append(
            f"| {row['size']} | {row['overlap']} | {row['num_chunks']} | {row['hit_rate']:.2f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    settings = [(6, 0), (10, 2), (20, 5), (len(DOCUMENT.split()), 0)]
    print(format_table(sweep(settings)))
