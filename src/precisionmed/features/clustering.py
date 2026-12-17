import json
import pandas as pd

from precisionmed.config import (
    MOLECULAR_TABLE_DIR,
)


def _read_clustering_table(
    filename: str
) -> list:

    path = MOLECULAR_TABLE_DIR / filename

    df = pd.read_csv(path)

    return json.loads(
        df.to_json(orient="records")
    )


def get_clustering_summary(
    top_k: int = 5
) -> dict:

    if not 1 <= top_k <= 20:
        raise ValueError("Invalid top_k")

    path = (
        MOLECULAR_TABLE_DIR
        / "clustering_evaluation.csv"
    )

    df = pd.read_csv(path)

    best = df.sort_values(
        "silhouette",
        ascending=False
    ).head(top_k)

    return {
        "analysis": "KMeans",
        "purpose": "exploratory_analysis",
        "top_configurations": json.loads(
            best.to_json(orient="records")
        ),
        "stability": _read_clustering_table(
            "clustering_stability.csv"
        ),
        "limitations": [
            "Clusters are exploratory molecular groups.",
            "Clusters are not validated clinical subtypes."
        ],
    }


def get_cluster_grade_association() -> dict:

    return {
        "grade_counts": _read_clustering_table(
            "cluster_grade_counts.csv"
        ),
        "grade_distribution": _read_clustering_table(
            "cluster_grade_distribution.csv"
        ),
        "association": _read_clustering_table(
            "cluster_grade_association.csv"
        ),
    }


def compare_clustering_methods() -> dict:

    return {
        "comparison": _read_clustering_table(
            "clustering_method_comparison.csv"
        ),
        "agreement": _read_clustering_table(
            "clustering_method_agreement.csv"
        ),
    }


def get_cluster_distinguishing_genes(
    max_rows: int = 50
) -> list:

    if not 1 <= max_rows <= 200:
        raise ValueError("Invalid row count")

    path = (
        MOLECULAR_TABLE_DIR
        / "cluster_distinguishing_genes.csv"
    )

    df = pd.read_csv(path)

    return json.loads(
        df.head(max_rows).to_json(
            orient="records"
        )
    )