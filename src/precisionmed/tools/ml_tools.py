import json
import pandas as pd

from .config import REPORT_DIR


MODEL_FILES = {
    "logistic_regression": {
        "metrics": "logistic_regression_metrics.json",
        "genes": "logistic_gene_importance.csv",
        "importance": "absolute_importance"
    },
    "xgboost": {
        "metrics": "xgboost_metrics.json",
        "genes": "xgb_gene_importance.csv",
        "importance": "mean_abs_shap"
    }
}


def _validate_model(model_name: str) -> None:

    if model_name not in MODEL_FILES:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available: {list(MODEL_FILES)}"
        )


def _validate_top_k(top_k: int) -> None:

    if not 1 <= top_k <= 500:
        raise ValueError("top_k must be between 1 and 500")


def get_model_metrics(model_name: str) -> dict:
    """Retrieve held-out test metrics for a trained model."""

    _validate_model(model_name)

    path = REPORT_DIR / MODEL_FILES[model_name]["metrics"]

    with open(path) as f:
        metrics = json.load(f)

    return {
        "model": model_name,
        "evaluation_split": "held_out_test",
        "metrics": metrics
    }


def get_top_genes(
    model_name: str,
    top_k: int = 10
) -> dict:
    """Retrieve ranked predictive gene importance."""

    _validate_model(model_name)
    _validate_top_k(top_k)

    config = MODEL_FILES[model_name]

    df = pd.read_csv(
        REPORT_DIR / config["genes"]
    )

    df = df.sort_values(
        config["importance"],
        ascending=False
    ).head(top_k)

    return {
        "model": model_name,
        "importance_method": config["importance"],
        "n_genes": len(df),
        "genes": json.loads(
            df.to_json(orient="records")
        ),
        "limitation": (
            "Predictive importance does not establish "
            "causality or clinical biomarker validity."
        )
    }


def compare_models() -> dict:
    """Compare both models on the same held-out test set."""

    return {
        "evaluation_split": "held_out_test",
        "models": [
            get_model_metrics("logistic_regression"),
            get_model_metrics("xgboost")
        ],
        "limitation": (
            "Performance differences are descriptive; "
            "statistical superiority has not been established."
        )
    }


def get_common_genes(top_k: int = 20) -> dict:
    """Retrieve genes ranked in the top-k of both models."""

    _validate_top_k(top_k)

    df = pd.read_csv(
        REPORT_DIR / "combined_gene_importance.csv"
    )

    common = df[
        (df["rank_logistic"] <= top_k) &
        (df["rank_xgb"] <= top_k)
    ].copy()

    common = common.sort_values("rank_xgb")

    return {
        "top_k": top_k,
        "n_common_genes": len(common),
        "genes": json.loads(
            common.to_json(orient="records")
        ),
        "limitation": (
            "Cross-model agreement is not independent "
            "biological validation."
        )
    }