
import json
from pathlib import Path

from precisionmed.retrieval.semantic_search import (
    ScientificRetriever,
)
from precisionmed.retrieval.literature_adapter import (
    LiteratureRetrievalAdapter,
)
from precisionmed.agents.literature_agent import (
    LiteratureAgent,
)
from precisionmed.evaluators.literature_evaluator import (
    LiteratureEvaluator,
)


def main():

    # 1. Load Day 9 publications
    path = Path(
        "data/processed/literature/publications.json"
    )

    with path.open("r", encoding="utf-8") as f:
        publications = json.load(f)

    print(f"Loaded publications: {len(publications)}")

    # 2. Initialize semantic retriever
    retriever = ScientificRetriever()
    retriever.build_index(publications)

    # 3. Initialize adapter
    adapter = LiteratureRetrievalAdapter(
        retriever=retriever,
        top_k=10,
    )

    # 4. Initialize evaluator
    evaluator = LiteratureEvaluator(
        min_publications=3,
        min_relevance=0.65,
    )

    # 5. Initialize Literature Agent
    agent = LiteratureAgent(
        retriever=adapter,
        evaluator=evaluator,
        max_retries=2,
    )

    # 6. Research question
    question = (
        "Which genes are associated with high-grade "
        "prostate cancer, and what scientific evidence "
        "supports their association with Gleason grade?"
    )

    print(f"\nResearch question:\n{question}")

    # 7. Execute agent
    result = agent.run(question)

    # 8. Display evaluation
    print("\n" + "=" * 70)
    print("LITERATURE AGENT RESULTS")
    print("=" * 70)

    print(f"Status: {result.status}")
    print(f"Attempts: {result.attempts}")
    print(f"Publications: {len(result.publications)}")

    print("\nEvaluation:")
    print(result.evaluation.model_dump_json(indent=2))

    print("\nQueries used:")
    for i, query in enumerate(result.queries_used, 1):
        print(f"{i}. {query}")

    # 9. Sort publications by relevance
    ranked = sorted(
        result.publications,
        key=lambda p: p.relevance_score or 0.0,
        reverse=True,
    )

    print("\nRetrieved publications:")

    for i, paper in enumerate(ranked, 1):

        print(f"\n[{i}] {paper.title}")
        print(f"PMID: {paper.pmid}")
        print(f"DOI: {paper.doi}")
        print(f"Year: {paper.year}")
        print(f"Score: {paper.relevance_score:.4f}")
        print(f"Abstract: {paper.abstract[:300]}...")

    # 10. Save structured results
    output = Path(
        "reports/literature_agent_result.json"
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
