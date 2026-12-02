
from .embeddings import BiomedicalEmbedder
from .vector_store import LiteratureVectorStore


class ScientificRetriever:
    def __init__(self, model_name=None):
        self.model_name = (
            model_name
            or "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.embedder = BiomedicalEmbedder(self.model_name)
        self.store = None

    def build_index(self, publications):
        valid = [
            p for p in publications
            if p.get("title")
            and p.get("abstract")
            and (p.get("pmid") or p.get("doi"))
        ]

        if not valid:
            raise ValueError("No valid publications")

        texts = [
            f"{p['title']}. {p['abstract']}"
            for p in valid
        ]

        vectors = self.embedder.encode(texts)

        self.store = LiteratureVectorStore(
            dimension=vectors.shape[1]
        )
        self.store.add(vectors, valid)

        return len(valid)

    def retrieve(self, question, top_k=5):
        if self.store is None:
            raise RuntimeError("Build or load an index first")

        query_vector = self.embedder.encode([question])
        return self.store.search(query_vector, k=top_k)
