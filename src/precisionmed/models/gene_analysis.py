import json
import pandas as pd

from precisionmed.config import ML_REPORT_DIR


IMPORTANCE_FILES = {
    "logistic_regression": (
        "logistic_gene_importance.csv"
    ),
    "xgboost": "xgb_gene_importance.csv",
    "combined": "combined_gene_importance.csv",
}


def load_gene_importance(
    model_name: str
) -> pd.DataFrame:

    if model_name not in IMPORTANCE_FILES:
        raise ValueError("Unsupported model")

    path = (
        ML_REPORT_DIR
        / IMPORTANCE_FILES[model_name]
    )

    return pd.read_csv(path)


def get_top_genes(
    model_name: str = "xgboost",
    top_k: int = 20
) -> dict:

    if model_name not in {
        "logistic_regression", "xgboost"
    }:
        raise ValueError("Unsupported model")

    if not 1 <= top_k <= 100:
        raise ValueError(
            "top_k must be between 1 and 100"
        )

    df = load_gene_importance(model_name)

    importance_column = {
        "logistic_regression": "absolute_importance",
        "xgboost": "mean_abs_shap"
    }[model_name]

    top_genes = df.sort_values(
        importance_column,
        ascending=False
    ).head(top_k)

    return {
        "model": model_name,
        "target": "Gleason score >= 8",
        "importance_method": importance_column,
        "n_genes": len(top_genes),
        "genes": json.loads(
            top_genes.to_json(orient="records")
        ),
        "source": str(
            ML_REPORT_DIR
            / IMPORTANCE_FILES[model_name]
        ),
        "limitations": [
            "Predictive importance is not causality.",
            "Independent biological validation is required."
        ],
    }


def compare_model_genes(
    top_k: int = 20
) -> dict:

    lr = get_top_genes(
        "logistic_regression", top_k
    )

    xgb = get_top_genes(
        "xgboost", top_k
    )

    lr_ids = {
        gene["gene_id"]
        for gene in lr["genes"]
    }

    xgb_ids = {
        gene["gene_id"]
        for gene in xgb["genes"]
    }

    common = lr_ids & xgb_ids
    union = lr_ids | xgb_ids

    common_genes = [
        gene for gene in xgb["genes"]
        if gene["gene_id"] in common
    ]

    return {
        "top_k": top_k,
        "n_common_genes": len(common),
        "common_genes": common_genes,
        "jaccard_similarity": (
            len(common) / len(union)
            if union else 0.0
        ),
        "interpretation": (
            "Genes ranked highly by both models "
            "are candidates for further investigation."
        ),
    }


def get_gene_details(gene: str) -> dict:

    df = load_gene_importance("combined")

    mask = df["gene_id"].str.upper().eq(
        gene.upper()
    )

    if "gene_name" in df.columns:

        mask |= (
            df["gene_name"]
            .fillna("")
            .str.upper()
            .eq(gene.upper())
        )

    matches = df.loc[mask]

    return {
        "query": gene,
        "found": not matches.empty,
        "genes": json.loads(
            matches.to_json(orient="records")
        ),
    }