import math

from precisionmed.schemas.ml_evaluation import (
    EvaluationIssue,
    MLEvaluationResult,
)


MAX_RETRIES = 2


class MLEvaluator:

    def __init__(
        self,
        max_retries: int = MAX_RETRIES
    ):

        self.max_retries = max_retries

        self.validators = {
            "cross_validation_results": self.validate_cross_validation_results,
            "common_important_genes": self.validate_common_important_genes,
            "gene_details": self.validate_gene_details,
            "pca_contributing_genes": self.validate_pca_contributing_genes,
            "pca_grade_association": self.validate_pca_grade_association,
            "clustering_summary": self.validate_clustering_summary,
            "cluster_grade_association": self.validate_cluster_grade_association,
            "clustering_method_comparison": self.validate_clustering_method_comparison,
            "cluster_distinguishing_genes": self.validate_cluster_distinguishing_genes,

            "model_performance":
                self.validate_model_performance,

            "model_comparison":
                self.validate_model_comparison,

            "important_genes":
                self.validate_important_genes,

            "pca_summary":
                self.validate_pca_summary,
        }

    @staticmethod
    def valid_number(value) -> bool:

        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    def evaluate(
        self,
        tool_name: str,
        result: dict | list,
        retry_count: int = 0
    ) -> MLEvaluationResult:

        validator = self.validators.get(
            tool_name
        )

        if validator is None:

            return MLEvaluationResult(
                status="failed",
                tool_name=tool_name,
                retry_count=retry_count,
                issues=[
                    EvaluationIssue(
                        code="VALIDATOR_NOT_IMPLEMENTED",
                        severity="error",
                        message=(
                            f"No validator for {tool_name}"
                        )
                    )
                ]
            )

        expected_type = list if tool_name in {
            "cross_validation_results", "pca_contributing_genes",
            "cluster_distinguishing_genes",
        } else dict
        if not isinstance(result, expected_type):

            return MLEvaluationResult(
                status="failed",
                tool_name=tool_name,
                retry_count=retry_count,
                issues=[
                    EvaluationIssue(
                        code="INVALID_RESULT_TYPE",
                        severity="error",
                        message=f"Expected {expected_type.__name__}"
                    )
                ]
            )

        issues, checks = validator(result)

        errors = [
            issue for issue in issues
            if issue.severity == "error"
        ]

        if not errors:

            status = "accepted"

        elif (
            retry_count < self.max_retries
            and all(
                issue.retryable
                for issue in errors
            )
        ):

            status = "retry"

        else:

            status = "failed"

        return MLEvaluationResult(
            status=status,
            tool_name=tool_name,
            issues=issues,
            checks_passed=checks,
            retry_count=retry_count
        )
    def validate_model_performance(
        self,
        result: dict):

        issues = []
        checks = []

        metrics = result.get("metrics")

        if not isinstance(metrics, dict):

            issues.append(
                EvaluationIssue(
                    code="MISSING_METRICS",
                    severity="error",
                    message="Metrics are missing",
                    corrective_action=(
                        "Retrieve the saved evaluation results"
                    ),
                    retryable=True
                )
            )

            return issues, checks

        required_metrics = [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
        ]

        for metric in required_metrics:

            value = metrics.get(metric)

            if not self.valid_number(value):

                issues.append(
                    EvaluationIssue(
                        code="INVALID_METRIC",
                        severity="error",
                        message=f"Invalid metric: {metric}"
                    )
                )

            elif not 0 <= value <= 1:

                issues.append(
                    EvaluationIssue(
                        code="METRIC_OUT_OF_RANGE",
                        severity="error",
                        message=(
                            f"{metric} must be between 0 and 1"
                        )
                    )
                )

            else:

                checks.append(f"{metric}_valid")

        n_samples = metrics.get("n_samples")

        if (
            not isinstance(n_samples, int)
            or isinstance(n_samples, bool)
            or n_samples <= 0
        ):

            issues.append(
                EvaluationIssue(
                    code="INVALID_SAMPLE_COUNT",
                    severity="error",
                    message="Invalid evaluation sample count"
                )
            )

        else:

            checks.append("sample_count_valid")

        if result.get("evaluation_type") != "held_out_test":

            issues.append(
                EvaluationIssue(
                    code="INVALID_EVALUATION_TYPE",
                    severity="error",
                    message=(
                        "Expected held-out test evaluation"
                    )
                )
            )

        else:

            checks.append("evaluation_type_valid")

        if not result.get("source"):

            issues.append(
                EvaluationIssue(
                    code="MISSING_SOURCE",
                    severity="error",
                    message="Source artifact is missing"
                )
            )

        else:

            checks.append("source_declared")

        auc = metrics.get("roc_auc")

        if self.valid_number(auc) and 0 <= auc <= 0.5:

            issues.append(
                EvaluationIssue(
                    code="LOW_DISCRIMINATION",
                    severity="warning",
                    message=(
                        "Model discrimination is at or "
                        "below chance level"
                    )
                )
            )

        return issues, checks
    def validate_important_genes(
        self,
        result: dict):

        issues = []
        checks = []

        genes = result.get("genes")

        if not isinstance(genes, list) or not genes:

            issues.append(
                EvaluationIssue(
                    code="MISSING_GENES",
                    severity="error",
                    message="No genes were returned",
                    corrective_action=(
                        "Retrieve the gene importance artifact"
                    ),
                    retryable=True
                )
            )

            return issues, checks

        model_name = result.get("model")

        importance_columns = {
            "logistic_regression":
                "absolute_importance",

            "xgboost":
                "mean_abs_shap"
        }

        importance_column = importance_columns.get(
            model_name
        )

        if importance_column is None:

            issues.append(
                EvaluationIssue(
                    code="UNKNOWN_MODEL",
                    severity="error",
                    message="Unsupported model name"
                )
            )

            return issues, checks

        gene_ids = []
        importance_values = []

        for gene in genes:

            if not isinstance(gene, dict):

                issues.append(
                    EvaluationIssue(
                        code="INVALID_GENE_RECORD",
                        severity="error",
                        message="Invalid gene record"
                    )
                )

                continue

            gene_id = gene.get("gene_id")

            if (
                not isinstance(gene_id, str)
                or not gene_id.strip()
            ):

                issues.append(
                    EvaluationIssue(
                        code="MISSING_GENE_ID",
                        severity="error",
                        message="Gene identifier missing"
                    )
                )

            else:

                gene_ids.append(gene_id)

            importance = gene.get(
                importance_column
            )

            if (
                not self.valid_number(importance)
                or importance < 0
            ):

                issues.append(
                    EvaluationIssue(
                        code="INVALID_IMPORTANCE",
                        severity="error",
                        message=(
                            f"Invalid importance for {gene_id}"
                        )
                    )
                )

            else:

                importance_values.append(importance)

        if len(gene_ids) != len(set(gene_ids)):

            issues.append(
                EvaluationIssue(
                    code="DUPLICATE_GENES",
                    severity="error",
                    message="Duplicate gene identifiers"
                )
            )

        else:

            checks.append("gene_ids_unique")

        if importance_values != sorted(
            importance_values,
            reverse=True
        ):

            issues.append(
                EvaluationIssue(
                    code="INCORRECT_RANKING",
                    severity="error",
                    message="Genes are not ranked correctly",
                    corrective_action=(
                        "Sort genes by importance descending"
                    ),
                    retryable=True
                )
            )

        else:

            checks.append("importance_ranking_valid")

        if result.get("n_genes") != len(genes):

            issues.append(
                EvaluationIssue(
                    code="GENE_COUNT_MISMATCH",
                    severity="error",
                    message="Reported gene count is incorrect"
                )
            )

        else:

            checks.append("gene_count_valid")

        if not result.get("source"):

            issues.append(
                EvaluationIssue(
                    code="MISSING_SOURCE",
                    severity="error",
                    message="Gene importance source missing"
                )
            )

        if not result.get("limitations"):

            issues.append(
                EvaluationIssue(
                    code="MISSING_LIMITATIONS",
                    severity="warning",
                    message="Scientific limitations missing"
                )
            )

        return issues, checks
    def validate_pca_summary(
        self,
        result: dict):

        issues = []
        checks = []

        components = result.get(
            "explained_variance"
        )

        if (
            not isinstance(components, list)
            or not components
        ):

            issues.append(
                EvaluationIssue(
                    code="MISSING_PCA_RESULTS",
                    severity="error",
                    message="PCA results are missing",
                    corrective_action=(
                        "Retrieve saved PCA variance results"
                    ),
                    retryable=True
                )
            )

            return issues, checks

        if not all(
            isinstance(row, dict)
            for row in components
        ):

            issues.append(
                EvaluationIssue(
                    code="INVALID_PCA_RECORD",
                    severity="error",
                    message="Invalid PCA component records"
                )
            )

        else:

            checks.append("component_records_valid")

        self._csv(components, "explained_variance", issues, checks)

        if result.get("purpose") != "exploratory_analysis":

            issues.append(
                EvaluationIssue(
                    code="INVALID_PCA_PURPOSE",
                    severity="error",
                    message=(
                        "PCA results must be identified "
                        "as exploratory analysis"
                    )
                )
            )

        else:

            checks.append("exploratory_purpose_valid")

        if not result.get("source"):

            issues.append(
                EvaluationIssue(
                    code="MISSING_SOURCE",
                    severity="error",
                    message="PCA source artifact missing"
                )
            )

        return issues, checks

    
    def validate_model_comparison(self, result: dict):
        issues, checks = [], []
        models = result.get("models")
        expected = ("logistic_regression", "xgboost")
        if result.get("evaluation_type") != "held_out_test":
            issues.append(EvaluationIssue(code="INVALID_EVALUATION_TYPE", severity="error", message="Expected held-out test comparison"))
        if not isinstance(models, dict) or set(models) != set(expected):
            issues.append(EvaluationIssue(code="MISSING_COMPARISON_MODELS", severity="error", message="Expected both supported models"))
            return issues, checks
        counts = []
        for name in expected:
            record = models[name]
            if not isinstance(record, dict) or record.get("model") != name:
                issues.append(EvaluationIssue(code="INVALID_MODEL_RECORD", severity="error", message=f"Invalid record for {name}"))
                continue
            model_issues, model_checks = self.validate_model_performance(record)
            issues.extend(model_issues)
            checks.extend(f"{name}:{check}" for check in model_checks)
            metrics = record.get("metrics")
            if isinstance(metrics, dict):
                counts.append(metrics.get("n_samples"))
        if len(counts) == 2 and counts[0] != counts[1]:
            issues.append(EvaluationIssue(code="TEST_SAMPLE_COUNT_MISMATCH", severity="error", message="Models have different test sample counts"))
        elif len(counts) == 2 and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in counts):
            checks.append("test_sample_counts_match")
        issues.append(EvaluationIssue(code="COHORT_IDENTITY_UNVERIFIED", severity="warning", message="Matching counts do not establish identical test patients"))
        if not isinstance(result.get("cross_validation_comparison"), dict) or not result["cross_validation_comparison"]:
            issues.append(EvaluationIssue(code="MISSING_COMPARISON_ARTIFACT", severity="error", message="Saved comparison results missing"))
        else:
            nested = result["cross_validation_comparison"]
            for name in expected:
                if nested.get(name) != models[name]:
                    self._issue(issues, "COMPARISON_INCONSISTENT", f"Nested metrics differ for {name}")
            cv_issues, cv_checks = self.validate_cross_validation_results(nested.get("cross_validation"))
            issues.extend(cv_issues)
            checks.extend(f"cv:{check}" for check in cv_checks)
        return issues, checks


    @staticmethod
    def _issue(issues, code, message, warning=False):
        issues.append(EvaluationIssue(code=code, severity="warning" if warning else "error", message=message))

    def _table(self, rows, label, issues, checks, *, allow_empty=False):
        if not isinstance(rows, list) or (not rows and not allow_empty) or any(not isinstance(r, dict) or not r for r in rows):
            self._issue(issues, "INVALID_TABLE", f"Invalid records: {label}")
            return []
        if rows and any(set(r) != set(rows[0]) for r in rows):
            self._issue(issues, "INCONSISTENT_COLUMNS", label)
        else:
            checks.append(f"{label}:records_valid")
        return rows

    def _range(self, value, low, high, label, issues):
        if not self.valid_number(value) or not low <= value <= high:
            self._issue(issues, "INVALID_STATISTIC", label)
            return False
        return True

    def _csv(self, rows, label, issues, checks):
        # CSV headers are not specified by the retrieval functions.
        # Check recognizable fields only; never claim full schema validation.
        rows = self._table(rows, label, issues, checks)
        bounded = {"accuracy", "balanced_accuracy", "precision", "recall", "f1", "f1_score", "roc_auc", "auroc", "average_precision", "p_value", "pvalue", "p_val", "p_adj", "adjusted_p_value", "fdr", "q_value", "cramers_v", "explained_variance_ratio", "cumulative_variance_ratio", "normalized_mutual_info", "nmi"}
        signed = {"silhouette", "silhouette_score", "ari", "adjusted_rand_index", "correlation", "spearman_r", "pearson_r"}
        for i, row in enumerate(rows):
            for key, value in row.items():
                k = key.lower().strip().replace(" ", "_")
                base = k.removeprefix("mean_").removesuffix("_mean")
                field = f"{label}[{i}].{key}"
                if k in bounded or base in bounded:
                    self._range(value, 0, 1, field, issues)
                elif k in signed or base in signed:
                    self._range(value, -1, 1, field, issues)
                elif k in {"loading", "coefficient", "log2_fold_change", "log2fc"}:
                    if not self.valid_number(value):
                        self._issue(issues, "INVALID_STATISTIC", field)
                elif k in {"absolute_loading", "abs_loading", "explained_variance", "chi2", "chi_square", "davies_bouldin", "calinski_harabasz"} or k.startswith("std_") or k.endswith("_std"):
                    self._range(value, 0, float("inf"), field, issues)
                elif k in {"n_clusters", "n_samples", "n_folds", "count"}:
                    if type(value) is not int or value < (0 if k == "count" else 2 if k in {"n_clusters", "n_folds"} else 1):
                        self._issue(issues, "INVALID_COUNT", field)
                elif k == "gene_id" and (not isinstance(value, str) or not value.strip()):
                    self._issue(issues, "MISSING_GENE_ID", field)
                elif isinstance(value, float) and not math.isfinite(value):
                    self._issue(issues, "NONFINITE_VALUE", field)
        self._issue(issues, "CSV_SCHEMA_UNVERIFIED", f"{label}: CSV headers, units and statistical design require artifact inspection", True)
        return rows

    def validate_cross_validation_results(self, result):
        issues, checks = [], []
        self._csv(result, "cross_validation", issues, checks)
        return issues, checks

    def validate_common_important_genes(self, result):
        issues, checks = [], []
        rows = self._table(result.get("common_genes"), "common_genes", issues, checks, allow_empty=True)
        k, n = result.get("top_k"), result.get("n_common_genes")
        ids = [r.get("gene_id") for r in rows]
        if any(not isinstance(x, str) or not x.strip() for x in ids) or len(set(x for x in ids if isinstance(x,str))) != len(ids):
            self._issue(issues, "INVALID_GENE_IDS", "Missing or duplicate common gene IDs")
        else:
            checks.append("common_gene_ids_valid")
        if type(k) is not int or not 1 <= k <= 100 or type(n) is not int or n != len(rows) or n > k:
            self._issue(issues, "GENE_COUNT_MISMATCH", "Invalid overlap count or top_k")
        else:
            checks.append("overlap_count_valid")
            j = result.get("jaccard_similarity")
            if self._range(j, 0, 1, "jaccard_similarity", issues):
                if (n == 0 and j != 0) or (n > 0 and not n/(2*k-n)-1e-9 <= j <= 1):
                    self._issue(issues, "INVALID_JACCARD", "Similarity inconsistent with overlap bounds")
                elif n > 0 and (j == 0 or not math.isclose(n/j, round(n/j), abs_tol=1e-7)):
                    self._issue(issues, "INVALID_JACCARD", "Implied union is not an integer")
                else:
                    checks.append("jaccard_bounds_valid")
        for row in rows:
            self._range(row.get("mean_abs_shap"), 0, float("inf"), "common gene SHAP", issues)
        self._issue(issues, "OVERLAP_MEMBERSHIP_UNVERIFIED", "Both complete ranked lists are required to verify overlap", True)
        return issues, checks

    def validate_gene_details(self, result):
        issues, checks = [], []
        rows = self._table(result.get("genes"), "genes", issues, checks, allow_empty=True)
        query = result.get("query")
        if not isinstance(query, str) or not query.strip():
            self._issue(issues, "INVALID_QUERY", "Missing gene query")
        elif any(not any(isinstance(r.get(k), str) and r[k].upper() == query.upper() for k in ("gene_id", "gene_name")) for r in rows):
            self._issue(issues, "GENE_QUERY_MISMATCH", "Returned gene does not match query")
        else:
            checks.append("gene_query_valid")
        if type(result.get("found")) is not bool or result["found"] != bool(rows):
            self._issue(issues, "FOUND_FLAG_MISMATCH", "found disagrees with returned genes")
        elif not rows:
            self._issue(issues, "GENE_NOT_FOUND", "No matching gene; do not infer absence in biology", True)
        for r in rows:
            if not isinstance(r.get("gene_id"), str) or not r["gene_id"].strip():
                self._issue(issues, "MISSING_GENE_ID", "Missing gene ID")
            for key in ("absolute_importance", "mean_abs_shap"):
                if key in r and r[key] is not None:
                    self._range(r[key], 0, float("inf"), key, issues)
        return issues, checks

    def validate_pca_contributing_genes(self, result):
        issues, checks = [], []
        self._csv(result, "pca_contributing_genes", issues, checks)
        return issues, checks

    def validate_pca_grade_association(self, result):
        issues, checks = [], []
        if result.get("available") is False:
            if not isinstance(result.get("reason"), str) or not result["reason"].strip():
                self._issue(issues, "MISSING_REASON", "Unavailable analysis requires reason")
            else:
                self._issue(issues, "ANALYSIS_UNAVAILABLE", result["reason"], True)
            return issues, checks
        if result.get("available") is not True or result.get("purpose") != "exploratory_analysis":
            self._issue(issues, "INVALID_PCA_ASSOCIATION", "Invalid availability or exploratory purpose")
        self._csv(result.get("results"), "pca_grade_association", issues, checks)
        return issues, checks

    def validate_clustering_summary(self, result):
        issues, checks = [], []
        if result.get("analysis") != "KMeans" or result.get("purpose") != "exploratory_analysis":
            self._issue(issues, "INVALID_CLUSTERING_PURPOSE", "Expected exploratory KMeans")
        rows = self._csv(result.get("top_configurations"), "top_configurations", issues, checks)
        scores = [r.get("silhouette") for r in rows]
        if all(self._range(v, -1, 1, "silhouette", issues) for v in scores) and scores:
            if scores != sorted(scores, reverse=True):
                self._issue(issues, "INCORRECT_RANKING", "Silhouette scores must descend")
            else:
                checks.append("silhouette_ranking_valid")
        self._csv(result.get("stability"), "stability", issues, checks)
        if not result.get("limitations"):
            self._issue(issues, "MISSING_LIMITATIONS", "Exploratory limitations missing", True)
        return issues, checks

    def validate_cluster_grade_association(self, result):
        issues, checks = [], []
        for key in ("grade_counts", "grade_distribution", "association"):
            self._csv(result.get(key), key, issues, checks)
        return issues, checks

    def validate_clustering_method_comparison(self, result):
        issues, checks = [], []
        for key in ("comparison", "agreement"):
            self._csv(result.get(key), key, issues, checks)
        return issues, checks

    def validate_cluster_distinguishing_genes(self, result):
        issues, checks = [], []
        self._csv(result, "cluster_distinguishing_genes", issues, checks)
        return issues, checks