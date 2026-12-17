from precisionmed.evaluators.ml_evaluator import (
    MLEvaluator
)

from precisionmed.models.evaluation import (
    get_model_metrics
)

from precisionmed.models.gene_analysis import (
    get_top_genes
)

from precisionmed.features.pca import (
    get_pca_summary
)


evaluator = MLEvaluator()


results = {
    "model_performance":
        get_model_metrics("xgboost"),

    "important_genes":
        get_top_genes("xgboost", top_k=10),

    "pca_summary":
        get_pca_summary(n_components=5)
}


for tool_name, result in results.items():

    evaluation = evaluator.evaluate(
        tool_name=tool_name,
        result=result
    )

    print(f"\nTool: {tool_name}")

    print(
        evaluation.model_dump_json(
            indent=2
        )
    )