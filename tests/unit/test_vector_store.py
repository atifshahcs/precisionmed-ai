
import numpy as np

from precisionmed.retrieval.vector_store import LiteratureVectorStore


def test_retrieval_and_persistence(tmp_path):
    store = LiteratureVectorStore(dimension=3)

    vectors = np.array(
        [[1, 0, 0], [0, 1, 0]],
        dtype=np.float32,
    )
    documents = [
        {"pmid": "1", "title": "Paper A"},
        {"pmid": "2", "title": "Paper B"},
    ]

    store.add(vectors, documents)

    query = np.array([1, 0, 0], dtype=np.float32)
    results = store.search(query, k=2)

    assert results[0]["pmid"] == "1"
    assert results[0]["similarity_score"] == 1.0

    store.save(tmp_path)
    restored = LiteratureVectorStore.load(tmp_path)

    assert restored.index.ntotal == 2
    assert restored.search(query, k=1)[0]["pmid"] == "1"
