
from precisionmed.evaluators.data_evaluator import (
    DataEvaluator,
)

from precisionmed.evaluators.ml_evaluator import (
    MLEvaluator,
)


def test_valid_cohort():

    evaluator = DataEvaluator()

    result = evaluator.evaluate(
        "cohort_summary",
        {
            "target": "high_grade",
            "total_patients": 100,
            "total_samples": 100,
            "class_distribution": [
                {"high_grade": 0, "patient_count": 60},
                {"high_grade": 1, "patient_count": 40},
            ],
        },
    )

    assert result.passed


def test_invalid_cohort():

    evaluator = DataEvaluator()

    result = evaluator.evaluate(
        "cohort_summary",
        {
            "target": "high_grade",
            "total_patients": 0,
            "total_samples": 0,
            "class_distribution": [],
        },
    )

    assert not result.passed
    assert result.issues
    assert result.corrective_actions


def test_missing_gene():

    evaluator = DataEvaluator()

    result = evaluator.evaluate(
        "gene_annotation",
        {
            "found": False,
            "annotations": [],
        },
    )

    assert not result.passed


def test_valid_ml_metrics():

    evaluator = MLEvaluator()

    result = evaluator.evaluate(
        "model_metrics",
        {
            "model": "xgboost",
            "evaluation_split": "held_out_test",
            "metrics": {
                "roc_auc": 0.85,
                "balanced_accuracy": 0.78,
                "f1": 0.76,
            },
        },
    )

    assert result.passed


def test_low_performance_is_valid():

    evaluator = MLEvaluator()

    result = evaluator.evaluate(
        "model_metrics",
        {
            "model": "xgboost",
            "evaluation_split": "held_out_test",
            "metrics": {
                "roc_auc": 0.51,
                "balanced_accuracy": 0.50,
            },
        },
    )

    assert result.passed


def test_invalid_ml_metrics():

    evaluator = MLEvaluator()

    result = evaluator.evaluate(
        "model_metrics",
        {
            "model": "xgboost",
            "evaluation_split": "held_out_test",
            "metrics": {
                "roc_auc": 1.5,
            },
        },
    )

    assert not result.passed


def test_empty_gene_intersection_is_valid():

    evaluator = MLEvaluator()

    result = evaluator.evaluate(
        "common_genes",
        {
            "top_k": 20,
            "n_common_genes": 0,
            "genes": [],
        },
    )

    assert result.passed
