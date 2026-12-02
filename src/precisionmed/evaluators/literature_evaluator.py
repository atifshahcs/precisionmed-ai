
from precisionmed.schemas.literature import (
    Publication,
    EvaluationResult,
)


class LiteratureEvaluator:
    def __init__(
        self,
        min_publications: int = 3,
        min_relevance: float = 0.65,
    ):
        self.min_publications = min_publications
        self.min_relevance = min_relevance

    def evaluate(
        self,
        publications: list[Publication],
    ) -> EvaluationResult:

        relevant = [
            p for p in publications
            if p.relevance_score is not None
            and p.relevance_score >= self.min_relevance
        ]

        citations_valid = all(
            bool(p.pmid or p.doi)
            for p in relevant
        ) and bool(relevant)

        coverage = len(relevant) >= self.min_publications

        mean_score = (
            sum(p.relevance_score for p in relevant)
            / len(relevant)
            if relevant else 0.0
        )

        reasons = []

        if not coverage:
            reasons.append(
                "Insufficient relevant publications"
            )

        if not citations_valid:
            reasons.append(
                "Missing publication identifiers"
            )

        accepted = coverage and citations_valid

        return EvaluationResult(
            accepted=accepted,
            relevance_score=mean_score,
            citation_validity=citations_valid,
            evidence_coverage=coverage,
            reasons=reasons,
            corrective_action=(
                None if accepted
                else "Expand biomedical search terms"
            ),
        )
