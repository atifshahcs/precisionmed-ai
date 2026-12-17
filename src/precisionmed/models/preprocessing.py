import numpy as np

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer,
)

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
)


def build_preprocessor(
    n_features: int = 500,
    scale: bool = False,
) -> Pipeline:

    steps = [
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        (
            "variance_filter",
            VarianceThreshold(threshold=0.01)
        ),
        (
            "feature_selection",
            SelectKBest(
                score_func=f_classif,
                k=n_features
            )
        )
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    return Pipeline(steps)


def get_selected_gene_ids(
    preprocessor,
    original_features
) -> np.ndarray:

    feature_names = np.asarray(
        original_features,
        dtype=object
    )

    for step_name, step in preprocessor.steps:

        if hasattr(step, "get_support"):

            mask = step.get_support()

            if len(mask) != len(feature_names):
                raise ValueError(
                    f"Feature mismatch at {step_name}"
                )

            feature_names = feature_names[mask]

    return feature_names