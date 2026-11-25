# src/precisionmed/features/preprocessing.py

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class GeneExpressionPreprocessor(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        min_tpm=1.0,
        min_prevalence=0.10,
        n_top_genes=5000
    ):
        self.min_tpm = min_tpm
        self.min_prevalence = min_prevalence
        self.n_top_genes = n_top_genes

    def fit(self, X, y=None):

        self._validate_expression(X)

        self.feature_names_in_ = X.columns.to_numpy()

        min_patients = int(
            np.ceil(self.min_prevalence * len(X))
        )

        # Expression prevalence filtering
        expressing_patients = (
            X >= self.min_tpm
        ).sum(axis=0)

        self.filtered_genes_ = (
            expressing_patients[
                expressing_patients >= min_patients
            ].index.tolist()
        )

        if not self.filtered_genes_:
            raise ValueError("No genes passed filtering.")

        # Log transformation
        X_log = np.log2(
            X[self.filtered_genes_] + 1
        )

        # Variance-based gene selection
        gene_variance = X_log.var(axis=0)

        self.selected_genes_ = (
            gene_variance
            .sort_values(ascending=False)
            .head(self.n_top_genes)
            .index.tolist()
        )

        return self

    def transform(self, X):

        check_is_fitted(self, "selected_genes_")

        self._validate_expression(X)

        missing_genes = set(
            self.selected_genes_
        ) - set(X.columns)

        if missing_genes:
            raise ValueError(
                f"{len(missing_genes)} required genes missing."
            )

        return np.log2(
            X[self.selected_genes_] + 1
        )

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "selected_genes_")

        return np.asarray(self.selected_genes_)

    @staticmethod
    def _validate_expression(X):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

        if not X.columns.is_unique:
            raise ValueError("Duplicate gene identifiers.")

        values = X.to_numpy()

        if not np.isfinite(values).all():
            raise ValueError("Invalid expression values.")

        if (values < 0).any():
            raise ValueError("Negative TPM values.")