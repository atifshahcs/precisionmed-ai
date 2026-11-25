# src/precisionmed/features/dimensionality.py

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA


def fit_pca(
    X,
    n_components=50,
    random_state=42
):

    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state
    )

    transformed = pca.fit_transform(X)

    pca_df = pd.DataFrame(
        transformed,
        index=X.index,
        columns=[
            f"PC{i + 1}"
            for i in range(n_components)
        ]
    )

    return pca, pca_df


def get_explained_variance(pca):

    return pd.DataFrame({
        "component": np.arange(
            1, pca.n_components_ + 1
        ),
        "explained_variance": (
            pca.explained_variance_
        ),
        "explained_variance_ratio": (
            pca.explained_variance_ratio_
        ),
        "cumulative_variance": np.cumsum(
            pca.explained_variance_ratio_
        )
    })


def get_pca_loadings(pca, gene_ids):

    return pd.DataFrame(
        pca.components_.T,
        index=pd.Index(gene_ids, name="gene_id"),
        columns=[
            f"PC{i + 1}"
            for i in range(pca.n_components_)
        ]
    )