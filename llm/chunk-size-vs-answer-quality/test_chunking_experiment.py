from chunking_experiment import (
    best_chunk_contains_answer,
    chunk_by_words,
    keyword_overlap_score,
    sweep,
)


def test_chunk_by_words_splits_into_overlapping_windows():
    text = "one two three four five six"
    chunks = chunk_by_words(text, size=3, overlap=1)
    assert [c.text for c in chunks] == ["one two three", "three four five", "five six"]


def test_chunk_by_words_single_chunk_when_size_covers_everything():
    text = "one two three"
    chunks = chunk_by_words(text, size=10, overlap=0)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_keyword_overlap_score_counts_shared_words_case_insensitively():
    assert (
        keyword_overlap_score(
            "What is a Database Index", "a database index speeds up reads"
        )
        == 3
    )


def test_keyword_overlap_score_is_zero_for_disjoint_vocabulary():
    assert keyword_overlap_score("retry loop", "fiscal year starts in april") == 0


def test_best_chunk_contains_answer_finds_a_fragment_in_a_wholly_relevant_chunk():
    chunks = chunk_by_words(
        "An index speeds up reads but slows down writes, because every insert must update it too.",
        size=100,
        overlap=0,
    )
    assert best_chunk_contains_answer(
        chunks, "what does an index do to writes", "slows down writes"
    )


def test_best_chunk_contains_answer_is_false_when_the_fragment_is_split_across_chunks():
    # size=4 splits "slows down writes" itself across two chunks of the tiny document below
    text = "An index speeds up reads but slows down writes for every insert"
    chunks = chunk_by_words(text, size=4, overlap=0)
    assert not best_chunk_contains_answer(
        chunks, "what does an index do to writes", "slows down writes"
    )


def test_sweep_reports_one_row_per_setting_with_consistent_chunk_counts():
    rows = sweep([(6, 0), (20, 5)])
    assert [(r["size"], r["overlap"]) for r in rows] == [(6, 0), (20, 5)]
    assert (
        rows[0]["num_chunks"] > rows[1]["num_chunks"]
    )  # smaller windows mean more chunks


def test_sweep_hit_rate_is_between_zero_and_one():
    rows = sweep([(6, 0), (93, 0)])
    assert all(0.0 <= row["hit_rate"] <= 1.0 for row in rows)
