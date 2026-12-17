
from unittest.mock import Mock, patch

from precisionmed.schemas.agent_result import (
    AgentResult,
    EvaluationResult,
)

from precisionmed.schemas.research_state import (
    ResearchTask,
    SpecialistResult,
)

from precisionmed.workflows.specialist_adapters import (
    DataAdapter,
    MLAdapter,
    LiteratureAdapter,
)


def make_task(agent, action):

    return ResearchTask(
        task_id="task_001",
        agent=agent,
        action=action,
        question="Test research question.",
    )


def test_data_adapter_success():

    agent = Mock()

    agent.run.return_value = AgentResult(
        task_id="task_001",
        agent="data",
        action="cohort_summary",
        status="success",
        results={
            "total_patients": 100
        },
        evaluation=EvaluationResult(
            passed=True
        ),
    )

    adapter = DataAdapter(agent)

    result = adapter.run(
        make_task("data", "cohort_summary")
    )

    assert isinstance(
        result, SpecialistResult
    )

    assert result.status == "accepted"
    assert result.original_status == "success"
    assert result.results["total_patients"] == 100
    assert result.evaluations[0]["passed"] is True

    agent.run.assert_called_once()


def test_data_adapter_needs_revision():

    agent = Mock()

    agent.run.return_value = AgentResult(
        task_id="task_001",
        agent="data",
        action="cohort_summary",
        status="needs_revision",
        errors=["Invalid cohort"],
    )

    result = DataAdapter(agent).run(
        make_task("data", "cohort_summary")
    )

    assert result.status == "needs_revision"
    assert "Invalid cohort" in result.errors


def test_wrong_agent_assignment():

    agent = Mock()

    result = DataAdapter(agent).run(
        make_task("ml", "analyze")
    )

    assert result.status == "failed"
    assert result.original_status == "exception"

    agent.run.assert_not_called()


def test_adapter_handles_exception():

    agent = Mock()

    agent.run.side_effect = RuntimeError(
        "Database unavailable"
    )

    result = DataAdapter(agent).run(
        make_task("data", "cohort_summary")
    )

    assert result.status == "failed"

    assert "Database unavailable" in (
        result.errors[0]
    )


@patch(
    "precisionmed.workflows.specialist_adapters."
    "run_ml_workflow"
)
def test_ml_adapter_success(mock_run):

    mock_run.return_value = {
        "status": "accepted",
        "agent_response": "Model comparison.",
        "tool_results": [
            {
                "tool_name": "model_comparison",
                "result": {"roc_auc": 0.85},
            }
        ],
        "evaluations": [],
        "retry_count": 1,
        "attempt_history": [
            {"attempt": 1, "status": "retry"},
            {"attempt": 2, "status": "accepted"},
        ],
    }

    adapter = MLAdapter(Mock())

    result = adapter.run(
        make_task("ml", "analyze")
    )

    assert result.status == "accepted"
    assert result.attempts == 2
    assert result.retry_count == 1
    assert len(result.attempt_history) == 2

    assert result.response == "Model comparison."

    assert (
        result.results["tool_results"][0]
        ["result"]["roc_auc"] == 0.85
    )

    mock_run.assert_called_once()


@patch(
    "precisionmed.workflows.specialist_adapters."
    "run_ml_workflow"
)
def test_ml_adapter_failed(mock_run):

    mock_run.return_value = {
        "status": "failed",
        "retry_count": 2,
        "feedback": "Missing model metrics",
        "evaluations": [
            {
                "tool_name": "model_comparison",
                "issues": [
                    {
                        "severity": "error",
                        "message": "Missing metrics",
                    }
                ],
            }
        ],
    }

    result = MLAdapter(Mock()).run(
        make_task("ml", "analyze")
    )

    assert result.status == "failed"
    assert result.attempts == 3
    assert result.retry_count == 2
    assert len(result.errors) > 0


@patch(
    "precisionmed.workflows.specialist_adapters."
    "run_ml_workflow"
)
def test_ml_preserves_warnings(mock_run):

    mock_run.return_value = {
        "status": "accepted",
        "evaluations": [
            {
                "tool_name": "ml_response",
                "issues": [
                    {
                        "severity": "warning",
                        "message": "Grounding unverified",
                    }
                ],
            }
        ],
    }

    result = MLAdapter(Mock()).run(
        make_task("ml", "analyze")
    )

    assert result.status == "accepted"

    assert any(
        "Grounding unverified" in limitation
        for limitation in result.limitations
    )


def mock_literature_result(status):

    result = Mock()

    result.status = status
    result.attempts = 2
    result.queries_used = ["query1", "query2"]

    publication = Mock()

    publication.model_dump.return_value = {
        "pmid": "123456",
        "title": "Mock publication",
    }

    result.publications = [publication]

    result.evaluation.model_dump.return_value = {
        "accepted": status == "accepted",
        "reasons": (
            []
            if status == "accepted"
            else ["Insufficient evidence"]
        ),
    }

    result.model_dump.return_value = {
        "status": status,
        "attempts": 2,
    }

    return result


def test_literature_adapter_success():

    agent = Mock()

    agent.run.return_value = (
        mock_literature_result("accepted")
    )

    result = LiteratureAdapter(agent).run(
        make_task("literature", "search")
    )

    assert result.status == "accepted"
    assert result.attempts == 2
    assert result.retry_count == 1

    assert (
        result.results["publications"][0]
        ["pmid"] == "123456"
    )


def test_literature_insufficient_evidence():

    agent = Mock()

    agent.run.return_value = (
        mock_literature_result(
            "insufficient_evidence"
        )
    )

    result = LiteratureAdapter(agent).run(
        make_task("literature", "search")
    )

    assert result.status == (
        "insufficient_evidence"
    )

    assert len(result.errors) > 0


def test_execution_time_recorded():

    agent = Mock()

    agent.run.return_value = AgentResult(
        task_id="task_001",
        agent="data",
        action="cohort_summary",
        status="success",
    )

    result = DataAdapter(agent).run(
        make_task("data", "cohort_summary")
    )

    assert result.execution_time_seconds >= 0


def test_unsupported_ml_action():

    result = MLAdapter(Mock()).run(
        make_task("ml", "search")
    )

    assert result.status == "failed"
    assert result.original_status == "exception"

def test_unsupported_literature_action():

    agent = Mock()

    result = LiteratureAdapter(agent).run(
        make_task("literature", "analyze")
    )

    assert result.status == "failed"
    assert result.original_status == "exception"

    agent.run.assert_not_called()
