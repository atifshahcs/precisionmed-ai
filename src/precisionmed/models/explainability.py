import numpy as np
import pandas as pd

from precisionmed.models.preprocessing import (
    get_selected_gene_ids,
)


def transform_model_features(
    model,
    X: pd.DataFrame
) -> pd.DataFrame:

    preprocessor = model.named_steps[
        "preprocessing"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    genes = get_selected_gene_ids(
        preprocessor,
        X.columns
    )

    if len(genes) != classifier.n_features_in_:
        raise ValueError("Feature count mismatch")

    transformed = pd.DataFrame(
        preprocessor.transform(X),
        columns=genes,
        index=X.index
    )

    np.testing.assert_allclose(
        model.predict_proba(X),
        classifier.predict_proba(
            transformed.to_numpy()
        ),
        rtol=1e-5,
        atol=1e-7
    )

    return transformed


def get_logistic_importance(
    model,
    original_features
) -> pd.DataFrame:

    preprocessor = model.named_steps[
        "preprocessing"
    ]

    classifier = model.named_steps[
        "classifier"
    ]

    if not np.array_equal(
        classifier.classes_, [0, 1]
    ):
        raise ValueError("Unexpected class order")

    genes = get_selected_gene_ids(
        preprocessor,
        original_features
    )

    coefficients = classifier.coef_.ravel()

    importance = pd.DataFrame({
        "gene_id": genes,
        "coefficient": coefficients,
        "absolute_importance": np.abs(
            coefficients
        ),
        "odds_ratio": np.exp(coefficients),
        "direction": np.where(
            coefficients > 0,
            "high_grade",
            np.where(
                coefficients < 0,
                "lower_grade",
                "neutral"
            )
        )
    })

    importance = importance.sort_values(
        "absolute_importance",
        ascending=False
    ).reset_index(drop=True)

    importance["rank"] = importance.index + 1

    return importance


def calculate_shap_values(model, X):

    import shap
    import xgboost as xgb

    X_transformed = transform_model_features(
        model, X
    )

    classifier = model.named_steps[
        "classifier"
    ]

    booster = classifier.get_booster()

    dmatrix = xgb.DMatrix(X_transformed)

    contributions = booster.predict(
        dmatrix,
        pred_contribs=True
    )

    return shap.Explanation(
        values=contributions[:, :-1],
        base_values=contributions[:, -1],
        data=X_transformed.to_numpy(),
        feature_names=(
            X_transformed.columns.tolist()
        )
    )


def get_shap_importance(
    shap_values
) -> pd.DataFrame:

    values = shap_values.values

    importance = pd.DataFrame({
        "gene_id": shap_values.feature_names,
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_shap": values.mean(axis=0),
        "std_shap": values.std(axis=0),
    })

    importance = importance.sort_values(
        "mean_abs_shap",
        ascending=False
    ).reset_index(drop=True)

    importance["rank"] = importance.index + 1

    return importance