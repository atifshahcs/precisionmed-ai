from typing import Literal

from langchain_core.tools import tool

from precisionmed.models.evaluation import (
    get_model_metrics,
    compare_models,
    get_cross_validation_results,
)

from precisionmed.models.gene_analysis import (
    get_top_genes,
    compare_model_genes,
    get_gene_details,
)

from precisionmed.features.pca import (
    get_pca_summary,
    get_pca_top_genes,
    get_pca_grade_association,
)

from precisionmed.features.clustering import (
    get_clustering_summary,
    get_cluster_grade_association,
    compare_clustering_methods,
    get_cluster_distinguishing_genes,
)


ModelName = Literal[
    "logistic_regression",
    "xgboost"
]


@tool
def model_performance(
    model_name: ModelName
) -> dict:
    """Retrieve saved held-out classification metrics
    for the requested prostate cancer model."""

    return get_model_metrics(model_name)


@tool
def model_comparison() -> dict:
    """Compare Logistic Regression and XGBoost
    using saved test and cross-validation results."""

    return {
        "evaluation_type": "held_out_test",
        "models": {
            name: get_model_metrics(name)
            for name in ("logistic_regression", "xgboost")
        },
        "cross_validation_comparison": compare_models(),
    }


@tool
def cross_validation_results() -> list:
    """Retrieve training cross-validation metrics."""

    return get_cross_validation_results()


@tool
def important_genes(
    model_name: ModelName = "xgboost",
    top_k: int = 20
) -> dict:
    """Retrieve ranked genes using SHAP importance
    or Logistic Regression coefficients."""

    return get_top_genes(model_name, top_k)


@tool
def common_important_genes(
    top_k: int = 20
) -> dict:
    """Find highly ranked genes shared by both
    predictive models."""

    return compare_model_genes(top_k)


@tool
def gene_details(gene: str) -> dict:
    """Retrieve model importance and annotations
    for an Ensembl gene ID or gene symbol."""

    return get_gene_details(gene)


@tool
def pca_summary(
    n_components: int = 10
) -> dict:
    """Retrieve exploratory PCA variance results."""

    return get_pca_summary(n_components)


@tool
def pca_contributing_genes(
    max_rows: int = 50
) -> list:
    """Retrieve genes contributing to principal
    components in the exploratory analysis."""

    return get_pca_top_genes(max_rows)


@tool
def pca_grade_association() -> dict:
    """Retrieve exploratory associations between
    principal components and cancer grade."""

    return get_pca_grade_association()


@tool
def clustering_summary(
    top_k: int = 5
) -> dict:
    """Retrieve clustering configurations,
    evaluation metrics and stability results."""

    return get_clustering_summary(top_k)


@tool
def cluster_grade_association() -> dict:
    """Retrieve associations between molecular
    clusters and prostate cancer grade."""

    return get_cluster_grade_association()


@tool
def clustering_method_comparison() -> dict:
    """Compare K-means and hierarchical clustering."""

    return compare_clustering_methods()


@tool
def cluster_distinguishing_genes(
    max_rows: int = 50
) -> list:
    """Retrieve genes distinguishing exploratory
    molecular clusters."""

    return get_cluster_distinguishing_genes(
        max_rows
    )


ML_TOOLS = [
    model_performance,
    model_comparison,
    cross_validation_results,
    important_genes,
    common_important_genes,
    gene_details,
    pca_summary,
    pca_contributing_genes,
    pca_grade_association,
    clustering_summary,
    cluster_grade_association,
    clustering_method_comparison,
    cluster_distinguishing_genes,
]