import pytest

from precisionmed.evaluators.ml_evaluator import (
    MLEvaluator
)


@pytest.fixture
def evaluator():

    return MLEvaluator(max_retries=2)


@pytest.fixture
def valid_result():

    return {
        "model": "xgboost",
        "evaluation_type": "held_out_test",
        "source": "test_metrics.json",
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


def test_valid_metrics(
    evaluator,
    valid_result
):

    result = evaluator.evaluate(
        "model_performance",
        valid_result
    )

    assert result.status == "accepted"


def test_invalid_auc(
    evaluator,
    valid_result
):

    valid_result["metrics"]["roc_auc"] = 1.5

    result = evaluator.evaluate(
        "model_performance",
        valid_result
    )

    assert result.status == "failed"


def test_low_auc(
    evaluator,
    valid_result
):

    valid_result["metrics"]["roc_auc"] = 0.45

    result = evaluator.evaluate(
        "model_performance",
        valid_result
    )

    assert result.status == "accepted"

    assert any(
        issue.code == "LOW_DISCRIMINATION"
        for issue in result.issues
    )


def test_missing_metrics_retry(evaluator):

    result = evaluator.evaluate(
        "model_performance",
        {},
        retry_count=0
    )

    assert result.status == "retry"


def test_retry_limit(evaluator):

    result = evaluator.evaluate(
        "model_performance",
        {},
        retry_count=2
    )

    assert result.status == "failed"


def test_empty_genes(evaluator):

    result = evaluator.evaluate(
        "important_genes",
        {"genes": []}
    )

    assert result.status == "retry"


def test_unknown_tool(evaluator):

    result = evaluator.evaluate(
        "unknown_tool",
        {}
    )

    assert result.status == "failed"