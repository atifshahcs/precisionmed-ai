import json
import pandas as pd

from precisionmed.config import (
    MOLECULAR_TABLE_DIR,
)


def get_pca_summary(
    n_components: int = 10
) -> dict:

    if not 1 <= n_components <= 50:
        raise ValueError("Invalid component count")

    path = (
        MOLECULAR_TABLE_DIR
        / "pca_explained_variance.csv"
    )

    df = pd.read_csv(path)

    return {
        "analysis": "PCA",
        "purpose": "exploratory_analysis",
        "transformation": "log2(TPM + 1)",
        "standardized": False,
        "input_features": 5000,
        "explained_variance": json.loads(
            df.head(n_components).to_json(
                orient="records"
            )
        ),
        "source": str(path),
        "limitations": [
            "PCA describes molecular variation.",
            "PCA is not a classification model.",
            "Analysis used the exploratory cohort."
        ],
    }


def get_pca_top_genes(
    max_rows: int = 50
) -> list:

    if not 1 <= max_rows <= 200:
        raise ValueError("Invalid row count")

    path = (
        MOLECULAR_TABLE_DIR
        / "pca_top_genes.csv"
    )

    df = pd.read_csv(path)

    return json.loads(
        df.head(max_rows).to_json(
            orient="records"
        )
    )


def get_pca_grade_association() -> dict:

    path = (
        MOLECULAR_TABLE_DIR
        / "pca_grade_association.csv"
    )

    if not path.exists():
        return {
            "available": False,
            "reason": (
                "PCA grade association results "
                "have not been saved."
            )
        }

    df = pd.read_csv(path)

    return {
        "available": True,
        "results": json.loads(
            df.to_json(orient="records")
        ),
        "purpose": "exploratory_analysis",
    }