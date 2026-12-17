
from typing import Any, Literal

from pydantic import BaseModel, Field


class AgentTask(BaseModel):
    """Structured task assigned to a specialist agent."""

    task_id: str

    agent: Literal["data", "ml"]

    action: str

    question: str = ""

    parameters: dict[str, Any] = Field(
        default_factory=dict
    )


class ToolResult(BaseModel):
    """Result returned by an individual tool."""

    tool_name: str

    success: bool

    data: dict[str, Any] = Field(
        default_factory=dict
    )

    error: str | None = None


class EvaluationResult(BaseModel):
    """Local quality evaluation."""

    passed: bool

    checks: dict[str, bool] = Field(
        default_factory=dict
    )

    issues: list[str] = Field(
        default_factory=list
    )

    corrective_actions: list[str] = Field(
        default_factory=list
    )


class AgentResult(BaseModel):
    """Final structured response from a specialist."""

    task_id: str

    agent: Literal["data", "ml"]

    action: str

    status: Literal[
        "success",
        "failed",
        "needs_revision"
    ]

    results: dict[str, Any] = Field(
        default_factory=dict
    )

    tool_calls: list[ToolResult] = Field(
        default_factory=list
    )

    evaluation: EvaluationResult | None = None

    errors: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    attempts: int = 1

    execution_time_seconds: float = 0.0
