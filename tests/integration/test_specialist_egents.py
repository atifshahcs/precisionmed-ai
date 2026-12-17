
import pytest

from precisionmed.agents.data_agent import DataAgent
from precisionmed.agents.ml_agent import MLAgent

from precisionmed.schemas.agent_result import AgentTask


@pytest.mark.parametrize(
    "action",
    [
        "cohort_summary",
        "clinical_summary",
        "data_quality",
    ],
)
def test_data_agent(action):

    agent = DataAgent()

    result = agent.run(
        AgentTask(
            task_id=f"test_{action}",
            agent="data",
            action=action,
        )
    )

    assert result.status == "success", result.errors
    assert result.evaluation.passed
    assert result.tool_calls


@pytest.mark.parametrize(
    "model_name",
    [
        "logistic_regression",
        "xgboost",
    ],
)
def test_ml_agent_metrics(model_name):

    agent = MLAgent()

    result = agent.run(
        AgentTask(
            task_id=f"test_{model_name}",
            agent="ml",
            action="model_metrics",
            parameters={"model_name": model_name},
        )
    )

    assert result.status == "success", result.errors
    assert result.evaluation.passed


def test_invalid_ml_model():

    agent = MLAgent()

    result = agent.run(
        AgentTask(
            task_id="invalid_model",
            agent="ml",
            action="model_metrics",
            parameters={
                "model_name": "unknown_model"
            },
        )
    )

    assert result.status == "failed"
    assert result.errors


def test_unsupported_data_action():

    agent = DataAgent()

    result = agent.run(
        AgentTask(
            task_id="invalid_action",
            agent="data",
            action="delete_database",
        )
    )

    assert result.status == "failed"
    assert result.errors
    assert not result.tool_calls


def test_cross_agent_gene_lookup():

    ml_agent = MLAgent()
    data_agent = DataAgent()

    ml_result = ml_agent.run(
        AgentTask(
            task_id="top_gene",
            agent="ml",
            action="top_genes",
            parameters={
                "model_name": "xgboost",
                "top_k": 1,
            },
        )
    )

    assert ml_result.status == "success", ml_result.errors

    gene_id = ml_result.results["genes"][0]["gene_id"]

    for action in [
        "gene_annotation",
        "gene_expression",
    ]:

        data_result = data_agent.run(
            AgentTask(
                task_id=f"lookup_{action}",
                agent="data",
                action=action,
                parameters={"gene_id": gene_id},
            )
        )

        assert (
            data_result.status == "success"
        ), data_result.errors

        assert data_result.evaluation.passed
