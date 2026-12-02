
import json
from pathlib import Path
import os
from precisionmed.retrieval.semantic_search import ScientificRetriever
from precisionmed.retrieval.literature_adapter import LiteratureRetrievalAdapter
from precisionmed.agents.literature_agent import LiteratureAgent
from precisionmed.evaluators.literature_evaluator import LiteratureEvaluator


def main():

    print(os.getcwd())
    # Load publications 
    path = Path("./data/interim/literature/publications.json")

    with path.open("r", encoding="utf-8") as f:
        publications = json.load(f)

    print(f"Loaded publications: {len(publications)}")

    # Initialize retriever and build index
    retriever = ScientificRetriever()
    retriever.build_index(publications)

    # Initialize adapter
    adapter = LiteratureRetrievalAdapter(
        retriever=retriever,
        top_k=10,
    )

    # Initialize evaluator
    evaluator = LiteratureEvaluator(
        min_publications=3,
        min_relevance=0.65,
    )

    # Initialize Literature Agent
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

    print(f"\nResearch question: {question}")

    # Execute agent
    result = agent.run(question)

    print("\n--- Agent Results ---")
    print(f"Status: {result.status}")
    print(f"Attempts: {result.attempts}")
    print(f"Publications: {len(result.publications)}")

    print("\n--- Evaluation ---")
    print(result.evaluation.model_dump_json(indent=2))

    print("\n--- Queries Used ---")
    for query in result.queries_used:
        print(query)

    print("\n--- Retrieved Publications ---")
    for i, paper in enumerate(result.publications, 1):
        print(f"\n{i}. {paper.title}")
        print(f"PMID: {paper.pmid}")
        print(f"DOI: {paper.doi}")
        print(f"Relevance: {paper.relevance_score}")

    # Save results
    output = Path("reports/literature_agent_result.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()
