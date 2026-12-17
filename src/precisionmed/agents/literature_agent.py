
import logging
import re

from collections.abc import Callable

from precisionmed.schemas.literature import (
    Publication,
    LiteratureResult,
)
from precisionmed.evaluators.literature_evaluator import (
    LiteratureEvaluator,
)


logger = logging.getLogger(__name__)

Retriever = Callable[[str], list[Publication]]


class LiteratureAgent:

    def __init__(
        self,
        retriever: Retriever,
        evaluator: LiteratureEvaluator,
        max_retries: int = 2,
    ):

        if not 0 <= max_retries <= 2:
            raise ValueError(
                "max_retries must be between 0 and 2"
            )

        self.retriever = retriever
        self.evaluator = evaluator
        self.max_retries = max_retries

    @staticmethod
    def gene_specific_queries(question: str) -> list[str] | None:
        if "prostate" not in question.lower():
            return None

        excluded = {"RNA", "DNA", "TCGA", "GEO", "SHAP", "AUC",
                    "PCR", "MRNA", "PSA", "AND", "OR", "NOT", "ML"}
        candidates = re.findall(r"\b[A-Z][A-Z0-9-]{1,14}\b", question)
        genes = list(dict.fromkeys(
            gene for gene in candidates if gene not in excluded
        ))
        if len(genes) != 1:
            return None

        gene = genes[0]
        disease = (
            '(TITLE_ABS:"prostate cancer" OR '
            'TITLE_ABS:"prostate adenocarcinoma" OR '
            'TITLE_ABS:"prostatic neoplasms")'
        )
        return [
            f'TITLE_ABS:"{gene}" AND TITLE_ABS:"prostate cancer"',
            f'TITLE_ABS:"{gene}" AND {disease}',
            f'"{gene}" AND (prostate OR prostatic)',
        ]

    def expand_query(
        self,
        question: str,
        attempt: int,
    ) -> str:

        gene_queries = self.gene_specific_queries(question)
        if gene_queries:
            return gene_queries[attempt]

        question_lower = question.lower()

        # Domain-specific query planning
        if (
            "prostate" in question_lower
            and any(
                term in question_lower
                for term in (
                    "gleason",
                    "high-grade",
                    "high grade",
                    "grade group",
                )
            )
        ):

            expansions = [
                (
                    '("prostate cancer" OR '
                    '"prostate adenocarcinoma") '
                    'AND ("Gleason score" OR "Gleason grade") '
                    'AND ("gene expression" OR transcriptomic*)'
                ),
                (
                    '("prostate cancer" OR '
                    '"prostate adenocarcinoma") '
                    'AND ("high grade" OR "grade group" '
                    'OR Gleason) '
                    'AND (biomarker* OR "differential expression")'
                ),
                (
                    '("prostate cancer" OR '
                    '"prostate adenocarcinoma") '
                    'AND (TCGA OR RNA-seq OR transcriptome) '
                    'AND (Gleason OR "histological grade")'
                ),
            ]

        else:
            expansions = [
                question,
                f"{question} gene expression",
                f"{question} molecular biomarkers",
            ]

        return expansions[attempt]

    def run(self, question: str) -> LiteratureResult:

        if not question.strip():
            raise ValueError("Question cannot be empty")

        queries_used = []
        publications = []
        errors = []
        successful_searches = 0

        # Reset dynamic adapter between research questions.
        reset = getattr(self.retriever, "reset", None)
        is_dynamic = callable(reset)

        if is_dynamic:
            reset(question)

        all_papers = {}

        for attempt in range(self.max_retries + 1):

            query = self.expand_query(question, attempt)

            if query in queries_used:
                break

            queries_used.append(query)

            print(
                f"\n[Agent] Attempt "
                f"{attempt + 1}/{self.max_retries + 1}"
            )

            try:
                papers = self.retriever(query)
                successful_searches += 1

                if is_dynamic:
                    # Dynamic adapter already accumulates and
                    # reranks all candidate publications.
                    publications = papers

                else:
                    # Preserve compatibility with static retrieval.
                    for paper in papers:
                        key = (
                            paper.pmid
                            or paper.doi
                            or paper.title
                        )
                        all_papers[key] = paper

                    publications = list(all_papers.values())

            except Exception as exc:

                message = (
                    f"Attempt {attempt + 1}: "
                    f"{type(exc).__name__}: {exc}"
                )

                errors.append(message)
                logger.exception("Literature retrieval failed")

                continue

            evaluation = self.evaluator.evaluate(
                publications
            )

            print(
                f"[Evaluator] Accepted: "
                f"{evaluation.accepted}"
            )

            print(
                f"[Evaluator] Relevance: "
                f"{evaluation.relevance_score:.4f}"
            )

            print(
                f"[Evaluator] Reasons: "
                f"{evaluation.reasons}"
            )

            if evaluation.accepted:

                evaluation.reasons.extend(errors)

                return LiteratureResult(
                    question=question,
                    status="accepted",
                    publications=publications,
                    evaluation=evaluation,
                    attempts=len(queries_used),
                    queries_used=queries_used,
                )

        evaluation = self.evaluator.evaluate(
            publications
        )

        evaluation.reasons.extend(errors)

        status = (
            "failed"
            if successful_searches == 0
            else "insufficient_evidence"
        )

        return LiteratureResult(
            question=question,
            status=status,
            publications=publications,
            evaluation=evaluation,
            attempts=len(queries_used),
            queries_used=queries_used,
        )