import json

from unittest.mock import Mock

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from precisionmed.workflows.ml_workflow import (
    build_ml_workflow,
    run_ml_workflow,
)


def create_agent_response(
    metrics,
    model_name="xgboost"
):

    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "model_performance",
                        "args": {
                            "model_name": model_name
                        },
                        "id": "call_1",
                        "type": "tool_call"
                    }
                ]
            ),

            ToolMessage(
                content=json.dumps(metrics),
                tool_call_id="call_1",
                name="model_performance"
            ),

            AIMessage(
                content="Model evaluation completed."
            )
        ]
    }


def valid_metrics():

    return {
        "model": "xgboost",
        "evaluation_type": "held_out_test",
        "source": "xgboost_metrics.json",
        "metrics": {
            "accuracy": 0.80,
            "balanced_accuracy": 0.78,
            "precision": 0.76,
            "recall": 0.75,
            "f1": 0.755,
            "roc_auc": 0.85,
            "n_samples": 100
        }
    }


def test_successful_workflow():

    agent = Mock()

    agent.invoke.return_value = (
        create_agent_response(
            valid_metrics()
        )
    )

    workflow = build_ml_workflow(agent)

    result = run_ml_workflow(
        workflow,
        "What is the XGBoost performance?"
    )

    assert result["status"] == "accepted"

    assert result["retry_count"] == 0

    assert len(
        result["attempt_history"]
    ) == 1

    assert agent.invoke.call_count == 1


def test_invalid_metrics_workflow():

    metrics = valid_metrics()

    metrics["metrics"]["roc_auc"] = 1.5

    agent = Mock()

    agent.invoke.return_value = (
        create_agent_response(metrics)
    )

    workflow = build_ml_workflow(agent)

    result = run_ml_workflow(
        workflow,
        "What is the XGBoost AUROC?"
    )

    assert result["status"] == "failed"

    assert result["retry_count"] == 0


def test_duplicate_call_detection():

    agent = Mock()

    agent.invoke.return_value = (
        create_agent_response({})
    )

    workflow = build_ml_workflow(agent)

    result = run_ml_workflow(
        workflow,
        "Retrieve model performance"
    )

    assert result["status"] == "failed"

    assert result["retry_count"] == 1

    assert any(
        issue["code"] == "REPEATED_TOOL_CALL"

        for evaluation in result["evaluations"]

        for issue in evaluation["issues"]
    )


def test_successful_recovery():

    agent = Mock()

    recovered_metrics = valid_metrics()

    recovered_metrics["model"] = (
        "logistic_regression"
    )

    agent.invoke.side_effect = [
        create_agent_response({}),

        create_agent_response(
            recovered_metrics,
            model_name="logistic_regression"
        )
    ]

    workflow = build_ml_workflow(agent)

    result = run_ml_workflow(
        workflow,
        "Retrieve an available model's performance"
    )

    assert result["status"] == "accepted"

    assert result["retry_count"] == 1

    assert len(
        result["attempt_history"]
    ) == 2


def test_no_tool_execution():

    agent = Mock()

    agent.invoke.return_value = {
        "messages": [
            AIMessage(
                content="No evidence available."
            )
        ]
    }

    workflow = build_ml_workflow(agent)

    result = run_ml_workflow(
        workflow,
        "Retrieve important genes"
    )

    assert result["status"] == "failed"


def test_agent_execution_failure():

    agent = Mock()

    agent.invoke.side_effect = RuntimeError(
        "LLM service unavailable"
    )

    workflow = build_ml_workflow(agent)

    result = run_ml_workflow(
        workflow,
        "Retrieve model performance"
    )

    assert result["status"] == "failed"

    assert result["retry_count"] == 0