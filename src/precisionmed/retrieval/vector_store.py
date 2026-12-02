
import json
from pathlib import Path

import faiss
import numpy as np


class LiteratureVectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []

    def add(self, vectors, documents):
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError("Invalid embedding dimensions")

        if len(vectors) != len(documents):
            raise ValueError("Vector/document count mismatch")

        self.index.add(np.ascontiguousarray(vectors))
        self.documents.extend(documents)

    def search(self, query_vector, k=5):
        if self.index.ntotal == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        query = query.reshape(1, -1)

        if query.shape[1] != self.dimension:
            raise ValueError("Query dimension mismatch")

        scores, indices = self.index.search(
            np.ascontiguousarray(query),
            min(k, self.index.ntotal),
        )

        return [
            {
                **self.documents[int(idx)],
                "similarity_score": float(score),
            }
            for score, idx in zip(scores[0], indices[0])
            if idx >= 0
        ]

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(path / "literature.faiss"),
        )

        with open(path / "metadata.json", "w") as f:
            json.dump(self.documents, f, indent=2)

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        index = faiss.read_index(str(path / "literature.faiss"))

        with open(path / "metadata.json") as f:
            documents = json.load(f)

        store = cls(index.d)
        store.index = index
        store.documents = documents

        if index.ntotal != len(documents):
            raise ValueError("Index and metadata are inconsistent")

        return store
