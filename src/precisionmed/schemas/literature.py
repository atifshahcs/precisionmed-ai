
from typing import Literal
from pydantic import BaseModel, Field


class Publication(BaseModel):
    title: str
    abstract: str = ""
    pmid: str | None = None
    doi: str | None = None
    year: int | None = None
    relevance_score: float | None = None


class EvaluationResult(BaseModel):
    accepted: bool
    relevance_score: float = Field(ge=0, le=1)
    citation_validity: bool
    evidence_coverage: bool
    reasons: list[str] = Field(default_factory=list)
    corrective_action: str | None = None


class LiteratureResult(BaseModel):
    question: str
    status: Literal[
        "accepted",
        "insufficient_evidence",
        "failed"
    ]
    publications: list[Publication]
    evaluation: EvaluationResult
    attempts: int
    queries_used: list[str]
