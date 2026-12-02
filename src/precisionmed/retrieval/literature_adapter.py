
from precisionmed.retrieval.semantic_search import (
    ScientificRetriever,
)
from precisionmed.schemas.literature import Publication


class LiteratureRetrievalAdapter:

    def __init__(
        self,
        retriever: ScientificRetriever,
        top_k: int = 10,
    ):
        self.retriever = retriever
        self.top_k = top_k

    def __call__(
        self,
        query: str,
    ) -> list[Publication]:

        results = self.retriever.retrieve(
            query,
            top_k=self.top_k,
        )

        publications = []

        for item in results:

            score = float(item["similarity_score"])

            publication = Publication(
                title=item["title"],
                abstract=item.get("abstract") or "",
                pmid=item.get("pmid") or None,
                doi=item.get("doi") or None,
                year=item.get("year"),
                relevance_score=score,
            )

            publications.append(publication)

        return publications



from precisionmed.retrieval.literature_client import (
    LiteratureClient,
)


class DynamicLiteratureRetrievalAdapter:

    def __init__(
        self,
        client: LiteratureClient,
        retriever: ScientificRetriever,
        top_k: int = 15,
        initial_limit: int = 100,
        retry_limit: int = 50,
    ):
        self.client = client
        self.retriever = retriever
        self.top_k = top_k
        self.initial_limit = initial_limit
        self.retry_limit = retry_limit

        self.publication_pool = []
        self.original_question = None
        self.search_history = []

    def reset(self, question: str):
        """Initialize an independent research session."""

        self.publication_pool = []
        self.search_history = []
        self.original_question = question

    @staticmethod
    def identifiers(paper: dict) -> set[str]:
        identifiers = set()

        if paper.get("pmid"):
            identifiers.add(
                f"pmid:{str(paper['pmid']).strip()}"
            )

        if paper.get("doi"):
            doi = str(paper["doi"]).strip().lower()
            doi = doi.removeprefix("https://doi.org/")
            identifiers.add(f"doi:{doi}")

        return identifiers

    def add_publications(
        self,
        publications: list[Publication],
    ) -> int:

        added = 0

        for paper in publications:

            record = paper.model_dump()

            if not record.get("title"):
                continue

            if not record.get("abstract"):
                continue

            ids = self.identifiers(record)

            if not ids:
                continue

            matches = [
                existing
                for existing in self.publication_pool
                if ids & self.identifiers(existing)
            ]

            if matches:
                # Preserve additional identifiers.
                existing = matches[0]

                for field in ("pmid", "doi"):
                    if not existing.get(field):
                        existing[field] = record.get(field)

                # Merge records linked by either identifier.
                for duplicate in matches[1:]:
                    for field in ("pmid", "doi"):
                        if not existing.get(field):
                            existing[field] = duplicate.get(field)

                    self.publication_pool.remove(duplicate)

                continue

            self.publication_pool.append(record)
            added += 1

        return added

    def __call__(
        self,
        query: str,
    ) -> list[Publication]:

        if self.original_question is None:
            self.reset(query)

        if query in self.search_history:
            raise ValueError(
                f"Repeated search query: {query}"
            )

        limit = (
            self.initial_limit
            if not self.search_history
            else self.retry_limit
        )

        self.search_history.append(query)

        print(f"\n[Retrieval] Search query: {query}")
        print(f"[Retrieval] API limit: {limit}")

        # 1. Retrieve new publications
        papers = self.client.search_europe_pmc(
            query=query,
            limit=limit,
        )

        print(f"[Retrieval] API returned: {len(papers)}")

        # 2. Accumulate and deduplicate
        added = self.add_publications(papers)

        print(f"[Retrieval] New publications: {added}")
        print(
            f"[Retrieval] Total unique publications: "
            f"{len(self.publication_pool)}"
        )

        if not self.publication_pool:
            return []

        # 3. Rebuild the semantic index
        indexed = self.retriever.build_index(
            self.publication_pool
        )

        print(f"[Retrieval] Indexed publications: {indexed}")

        # 4. Always rank against the original question
        results = self.retriever.retrieve(
            self.original_question,
            top_k=min(self.top_k, indexed),
        )

        # 5. Convert results to Publication objects
        publications = []

        for item in results:

            record = dict(item)

            record["relevance_score"] = float(
                record.pop("similarity_score")
            )

            publications.append(
                Publication.model_validate(record)
            )

        return publications
