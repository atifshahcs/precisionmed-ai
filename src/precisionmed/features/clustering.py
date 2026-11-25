# src/precisionmed/features/clustering.py

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)


def evaluate_clustering(X, labels):

    sizes = np.unique(
        labels,
        return_counts=True
    )[1]

    return {
        "silhouette": silhouette_score(X, labels),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "calinski_harabasz": calinski_harabasz_score(
            X, labels
        ),
        "min_cluster_size": int(sizes.min()),
        "max_cluster_size": int(sizes.max())
    }


def run_kmeans(
    X,
    n_clusters=2,
    n_init=20,
    random_state=42
):

    model = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state
    )

    labels = model.fit_predict(X)

    metrics = evaluate_clustering(X, labels)

    metrics["inertia"] = model.inertia_

    return model, labels, metrics


def evaluate_stability(
    X,
    reference_labels,
    n_clusters,
    seeds=range(10),
    n_init=20
):

    results = []

    for seed in seeds:

        model = KMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=seed
        )

        labels = model.fit_predict(X)

        results.append({
            "random_seed": seed,
            "adjusted_rand_index": adjusted_rand_score(
                reference_labels,
                labels
            )
        })

    return pd.DataFrame(results)