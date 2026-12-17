
import pytest

from pydantic import ValidationError

from precisionmed.schemas.research_state import (
    ResearchTask,
    SpecialistResult,
    ExecutionEvent,
    initialize_research_state,
)


def test_initialize_research_state():

    state = initialize_research_state(
        "Which genes predict high-grade prostate cancer?"
    )

    assert state["status"] == "pending"
    assert state["plan"] == []
    assert state["specialist_results"] == {}
    assert state["global_retry_count"] == 0
    assert state["current_task_id"] is None


def test_empty_question():

    with pytest.raises(ValueError):
        initialize_research_state("   ")


def test_valid_research_task():

    task = ResearchTask(
        task_id="task_001",
        agent="data",
        action="cohort_summary",
        question="Retrieve cohort summary.",
    )

    assert task.agent == "data"
    assert task.status == "pending"
    assert task.depends_on == []


def test_invalid_agent():

    with pytest.raises(ValidationError):

        ResearchTask(
            task_id="task_001",
            agent="unknown_agent",
            action="analyze",
            question="Test question.",
        )


def test_task_dependencies():

    task = ResearchTask(
        task_id="task_002",
        agent="literature",
        action="search",
        question="Find supporting evidence.",
        depends_on=["task_001"],
    )

    assert task.depends_on == ["task_001"]


def test_specialist_result():

    result = SpecialistResult(
        task_id="task_001",
        agent="ml",
        action="analyze",
        status="accepted",
        original_status="accepted",
        response="Test response.",
        attempts=2,
        retry_count=1,
    )

    assert result.status == "accepted"
    assert result.retry_count == 1
    assert result.attempts == 2


def test_invalid_retry_count():

    with pytest.raises(ValidationError):

        SpecialistResult(
            task_id="task_001",
            agent="ml",
            action="analyze",
            status="accepted",
            original_status="accepted",
            retry_count=-1,
        )


def test_independent_research_states():

    state_a = initialize_research_state(
        "First question"
    )

    state_b = initialize_research_state(
        "Second question"
    )

    state_a["completed_tasks"].append(
        "task_001"
    )

    assert state_b["completed_tasks"] == []


def test_execution_event():

    event = ExecutionEvent(
        event="task_completed",
        task_id="task_001",
        agent="data",
        status="accepted",
        message="Cohort retrieved successfully.",
    )

    assert event.event == "task_completed"
    assert event.agent == "data"


def test_preserve_raw_result():

    result = SpecialistResult(
        task_id="task_001",
        agent="ml",
        action="analyze",
        status="accepted",
        original_status="accepted",
        raw_result={
            "tool_results": [
                {"tool_name": "model_comparison"}
            ],
            "retry_count": 1,
        },
    )

    serialized = result.model_dump()

    assert (
        serialized["raw_result"]["tool_results"][0]
        ["tool_name"] == "model_comparison"
    )
