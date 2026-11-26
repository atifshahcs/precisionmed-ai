import json

from precisionmed.tools.data_tools import (
    get_cohort_summary,
    get_gene_annotation,
    get_gene_expression_summary
)

from precisionmed.tools.ml_tools import (
    get_model_metrics,
    get_top_genes,
    compare_models,
    get_common_genes
)


def main():

    gene_id = "ENSG00000139880.19"

    tests = {
        "Cohort summary":
            lambda: get_cohort_summary(),

        "Gene annotation":
            lambda: get_gene_annotation(gene_id),

        "Gene expression":
            lambda: get_gene_expression_summary(gene_id),

        "Logistic metrics":
            lambda: get_model_metrics("logistic_regression"),

        "XGBoost metrics":
            lambda: get_model_metrics("xgboost"),

        "Top XGBoost genes":
            lambda: get_top_genes("xgboost", 5),

        "Model comparison":
            lambda: compare_models(),

        "Common genes":
            lambda: get_common_genes(20)
    }

    for name, func in tests.items():

        print(f"\n{'=' * 50}")
        print(name)

        result = func()

        print(json.dumps(
            result,
            indent=2,
            allow_nan=False
        ))

    print("\nAll agent tools executed successfully.")


if __name__ == "__main__":
    main()