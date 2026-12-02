
from pathlib import Path
import time

from precisionmed.retrieval.literature_client import (
    LiteratureClient,
)
from precisionmed.retrieval.semantic_search import (
    ScientificRetriever,
)
from precisionmed.retrieval.literature_adapter import (
    DynamicLiteratureRetrievalAdapter,
)
from precisionmed.agents.literature_agent import (
    LiteratureAgent,
)
from precisionmed.evaluators.literature_evaluator import (
    LiteratureEvaluator,
)


def main():

    start = time.perf_counter()

    # Initialize components
    client = LiteratureClient()

    retriever = ScientificRetriever()

    adapter = DynamicLiteratureRetrievalAdapter(
        client=client,
        retriever=retriever,
        top_k=15,
        initial_limit=100,
        retry_limit=50,
    )

    evaluator = LiteratureEvaluator(
        min_publications=3,
        min_relevance=0.65,
    )

    agent = LiteratureAgent(
        retriever=adapter,
        evaluator=evaluator,
        max_retries=2,
    )

    question = (
        "Which genes are associated with high-grade "
        "prostate cancer, and what scientific evidence "
        "supports their association with Gleason grade?"
    )

    print(f"\nResearch question:\n{question}")

    # Execute agent
    result = agent.run(question)

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("DYNAMIC LITERATURE AGENT RESULTS")
    print("=" * 70)

    print(f"Status: {result.status}")
    print(f"Attempts: {result.attempts}")
    print(f"Execution time: {elapsed:.2f} seconds")

    print(
        f"Unique candidate publications: "
        f"{len(adapter.publication_pool)}"
    )

    print(
        f"Retrieved publications: "
        f"{len(result.publications)}"
    )

    print("\n--- Evaluation ---")
    print(
        result.evaluation.model_dump_json(indent=2)
    )

    print("\n--- Queries Used ---")

    for i, query in enumerate(
        result.queries_used, 1
    ):
        print(f"{i}. {query}")

    print("\n--- Ranked Publications ---")

    ranked = sorted(
        result.publications,
        key=lambda p: p.relevance_score or 0.0,
        reverse=True,
    )

    for i, paper in enumerate(ranked, 1):

        print(f"\n{i}. {paper.title}")
        print(f"PMID: {paper.pmid}")
        print(f"DOI: {paper.doi}")
        print(f"Year: {paper.year}")
        print(f"Relevance: {paper.relevance_score:.4f}")

        print(f"Abstract: {paper.abstract[:400]}...")

    qualifying = [
        paper for paper in ranked
        if paper.relevance_score is not None
        and paper.relevance_score >= 0.65
    ]

    print(
        f"\nPublications above threshold: "
        f"{len(qualifying)}"
    )

    # Save results
    output = Path(
        "reports/dynamic_literature_agent_result.json"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
