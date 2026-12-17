import math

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

        scored = [
            p for p in publications
            if p.relevance_score is not None
            and math.isfinite(p.relevance_score)
        ]

        relevant = [
            p for p in scored
            if p.relevance_score >= self.min_relevance
        ]

        # Check identifiers independently of relevance.
        citations_valid = bool(publications) and all(
            bool(p.pmid or p.doi)
            for p in publications
        )

        coverage = (
            len(relevant) >= self.min_publications
        )

        # Report actual mean retrieval similarity.
        mean_score = (
            sum(p.relevance_score for p in scored)
            / len(scored)
            if scored else 0.0
        )

        best_score = max(
            (p.relevance_score for p in scored),
            default=0.0,
        )

        reasons = []

        if not publications:
            reasons.append(
                "No publications retrieved"
            )

        if publications and not scored:
            reasons.append(
                "Missing valid relevance scores"
            )

        if not coverage:
            reasons.append(
                f"Insufficient relevant publications: "
                f"{len(relevant)}/{self.min_publications}. "
                f"Best score: {best_score:.4f}. "
                f"Threshold: {self.min_relevance:.4f}"
            )

        if publications and not citations_valid:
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
                else "Refine biomedical search terms"
            ),
        )