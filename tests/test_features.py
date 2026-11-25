import numpy as np
import pandas as pd

from precisionmed.features import (
    GeneExpressionPreprocessor,
    fit_pca,
    get_explained_variance,
    run_kmeans
)


def test_preprocessing():

    X = pd.DataFrame({
        "gene_1": [2, 3, 4, 5],
        "gene_2": [0, 0, 0, 0],
        "gene_3": [1, 4, 2, 8]
    })

    processor = GeneExpressionPreprocessor(
        min_tpm=1,
        min_prevalence=0.5,
        n_top_genes=2
    )

    transformed = processor.fit_transform(X)

    assert transformed.shape == (4, 2)
    assert "gene_2" not in transformed.columns
    assert np.isfinite(transformed.to_numpy()).all()


def test_preprocessing_no_leakage():

    X_train = pd.DataFrame({
        "gene_1": [2, 3, 4, 5],
        "gene_2": [0, 0, 0, 0]
    })

    X_test = pd.DataFrame({
        "gene_1": [3, 4],
        "gene_2": [100, 200]
    })

    processor = GeneExpressionPreprocessor()

    processor.fit(X_train)

    transformed = processor.transform(X_test)

    assert list(transformed.columns) == ["gene_1"]


def test_pca():

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(30, 10))
    )

    pca, transformed = fit_pca(
        X,
        n_components=5
    )

    assert transformed.shape == (30, 5)
    assert transformed.index.equals(X.index)

    variance = get_explained_variance(pca)

    assert len(variance) == 5
    assert variance["cumulative_variance"].iloc[-1] <= 1


def test_clustering():

    rng = np.random.default_rng(42)

    X = np.vstack([
        rng.normal(0, 0.5, size=(30, 5)),
        rng.normal(5, 0.5, size=(30, 5))
    ])

    model, labels, metrics = run_kmeans(
        X,
        n_clusters=2
    )

    assert len(labels) == 60
    assert len(np.unique(labels)) == 2
    assert metrics["silhouette"] > 0.5