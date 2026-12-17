from typing import Literal

from pydantic import BaseModel, Field


class EvaluationIssue(BaseModel):

    code: str

    severity: Literal[
        "warning",
        "error"
    ]

    message: str

    corrective_action: str | None = None

    retryable: bool = False


class MLEvaluationResult(BaseModel):

    status: Literal[
        "accepted",
        "retry",
        "failed"
    ]

    tool_name: str

    issues: list[EvaluationIssue] = Field(
        default_factory=list
    )

    checks_passed: list[str] = Field(
        default_factory=list
    )

    retry_count: int = 0

    @property
    def passed(self) -> bool:

        return self.status == "accepted"