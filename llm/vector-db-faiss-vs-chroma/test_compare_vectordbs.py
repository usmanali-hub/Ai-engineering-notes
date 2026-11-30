from compare_vectordbs import compare, make_vectors, query_chroma, query_faiss


def test_make_vectors_are_unit_normalised():
    vectors = make_vectors(10, 4)
    norms = (vectors**2).sum(axis=1) ** 0.5
    for norm in norms:
        assert abs(norm - 1.0) < 1e-5


def test_faiss_and_chroma_agree_on_the_nearest_match_to_itself():
    vectors = make_vectors(50, 8)
    query = vectors[3]
    faiss_result = query_faiss(vectors, query, k=1)
    chroma_result = query_chroma(vectors, query, k=1)
    assert faiss_result.ids[0] == 3
    assert chroma_result.ids[0] == 3


def test_compare_returns_one_result_per_library_with_matching_k():
    faiss_result, chroma_result = compare(n=100, dim=8, k=5)
    assert faiss_result.library == "faiss"
    assert chroma_result.library == "chroma"
    assert len(faiss_result.ids) == 5
    assert len(chroma_result.ids) == 5


def test_both_libraries_report_a_nonnegative_elapsed_time():
    faiss_result, chroma_result = compare(n=50, dim=8, k=3)
    assert faiss_result.seconds >= 0.0
    assert chroma_result.seconds >= 0.0
