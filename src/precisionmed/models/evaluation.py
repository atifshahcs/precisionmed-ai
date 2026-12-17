import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from precisionmed.config import (
    MODEL_FILES,
    ML_REPORT_DIR,
)


def load_model(model_name: str):

    if model_name not in MODEL_FILES:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    path = MODEL_FILES[model_name]

    if not path.exists():
        raise FileNotFoundError(path)

    return joblib.load(path)


def get_model_metrics(model_name: str) -> dict:
    """Retrieve saved held-out test results."""

    if model_name not in MODEL_FILES:
        raise ValueError("Unsupported model")

    path = (
        ML_REPORT_DIR
        / f"{model_name}_metrics.json"
    )

    with open(path) as f:
        metrics = json.load(f)

    return {
        "model": model_name,
        "evaluation_type": "held_out_test",
        "metrics": metrics,
        "source": str(path),
    }


def get_cross_validation_results() -> list:

    path = (
        ML_REPORT_DIR
        / "cross_validation_results.csv"
    )

    df = pd.read_csv(path)

    return json.loads(
        df.to_json(orient="records")
    )


def compare_models() -> dict:

    return {
        "target": "Gleason score >= 8",
        "logistic_regression": get_model_metrics(
            "logistic_regression"
        ),
        "xgboost": get_model_metrics(
            "xgboost"
        ),
        "cross_validation": (
            get_cross_validation_results()
        ),
    }


def evaluate_classifier(
    model,
    X_test,
    y_test
) -> dict:
    """Offline reproduction of notebook 06."""

    y_pred = model.predict(X_test)

    positive_idx = list(
        model.classes_
    ).index(1)

    y_prob = model.predict_proba(
        X_test
    )[:, positive_idx]

    return {
        "n_samples": int(len(y_test)),

        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, y_pred)
        ),

        "precision": float(
            precision_score(
                y_test, y_pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test, y_pred, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_test, y_pred, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_test, y_prob)
        ),

        "average_precision": float(
            average_precision_score(y_test, y_prob)
        ),

        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).tolist(),
    }