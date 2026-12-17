
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


AgentName = Literal[
    "data",
    "ml",
    "literature",
]

PlanStatus = Literal[
    "supported",
    "partially_supported",
    "unsupported",
]

AgentAction = Literal[
    "cohort_summary",
    "clinical_summary",
    "data_quality",
    "gene_annotation",
    "gene_expression",
    "analyze",
    "search",
]

TaskStatus = Literal[
    "pending",
    "running",
    "accepted",
    "needs_revision",
    "insufficient_evidence",
    "failed",
    "skipped",
]


ResearchStatus = Literal[
    "pending",
    "planning",
    "running",
    "ready_for_validation",
    "completed",
    "partial",
    "unsupported",
    "failed",
]


class ResearchTask(BaseModel):

    task_id: str = Field(min_length=1)

    agent: AgentName

    action: AgentAction

    question: str = Field(min_length=1)

    parameters: dict[str, Any] = Field(
        default_factory=dict
    )

    depends_on: list[str] = Field(
        default_factory=list
    )

    status: TaskStatus = "pending"


class SpecialistResult(BaseModel):
    """Common result interface for specialist agents."""

    task_id: str

    agent: AgentName

    action: str

    status: TaskStatus

    original_status: str

    response: str = ""

    results: dict[str, Any] = Field(
        default_factory=dict
    )

    evaluations: list[dict[str, Any]] = Field(
        default_factory=list
    )

    errors: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    attempts: int = Field(default=1, ge=1)

    retry_count: int = Field(default=0, ge=0)

    execution_time_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )

    attempt_history: list[dict[str, Any]] = Field(
        default_factory=list
    )

    raw_result: dict[str, Any] = Field(
        default_factory=dict
    )


class ExecutionEvent(BaseModel):
    """Traceable event in the research workflow."""

    event: str

    task_id: str | None = None

    agent: AgentName | None = None

    status: str

    message: str = ""

    details: dict[str, Any] = Field(
        default_factory=dict
    )


class ResearchState(TypedDict, total=False):
    """Shared state of the supervisor LangGraph."""

    plan_status: PlanStatus

    planning_limitations: list[str]

    dependency_context: dict[str, Any]

    # Original research question
    question: str

    # Supervisor planning
    plan: list[dict[str, Any]]
    planning_reason: str

    # Execution control
    current_task_id: str | None
    current_agent: AgentName | None

    # Results indexed by task ID
    specialist_results: dict[str, dict[str, Any]]

    # Execution tracking
    completed_tasks: list[str]
    failed_tasks: list[str]
    skipped_tasks: list[str]

    execution_history: list[dict[str, Any]]

    # Feedback and diagnostics
    errors: list[str]
    limitations: list[str]
    feedback: str

    # Reserved
    global_validation: dict[str, Any]
    global_retry_count: int

    # Final research output
    consolidated_results: dict[str, Any]
    final_report: str

    status: ResearchStatus


def initialize_research_state(
    question: str,
) -> ResearchState:
    """Create an independent state for a research run."""

    plan_status="supported",

    planning_limitations=[],

    dependency_context={},

    question = question.strip()

    if not question:
        raise ValueError(
            "Research question cannot be empty."
        )

    return ResearchState(
        question=question,
        plan=[],
        planning_reason="",
        current_task_id=None,
        current_agent=None,
        specialist_results={},
        completed_tasks=[],
        failed_tasks=[],
        skipped_tasks=[],
        execution_history=[],
        errors=[],
        limitations=[],
        feedback="",
        global_validation={},
        global_retry_count=0,
        consolidated_results={},
        final_report="",
        status="pending",
    )
