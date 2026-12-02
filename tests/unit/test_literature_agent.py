
from precisionmed.agents.literature_agent import LiteratureAgent
from precisionmed.evaluators.literature_evaluator import LiteratureEvaluator
from precisionmed.schemas.literature import Publication


def make_papers():
    return [
        Publication(
            title=f"Study {i}",
            abstract="Prostate cancer gene expression",
            pmid=str(10000 + i),
            relevance_score=0.85,
        )
        for i in range(3)
    ]


def test_success():
    agent = LiteratureAgent(
        retriever=lambda query: make_papers(),
        evaluator=LiteratureEvaluator(),
    )

    result = agent.run(
        "Genes associated with high-grade prostate cancer"
    )

    assert result.status == "accepted"
    assert result.attempts == 1
    assert len(result.publications) == 3


def test_retry_limit():
    agent = LiteratureAgent(
        retriever=lambda query: [],
        evaluator=LiteratureEvaluator(),
        max_retries=2,
    )

    result = agent.run("Unknown molecular association")

    assert result.status == "insufficient_evidence"
    assert result.attempts == 3
    assert len(result.queries_used) == 3
