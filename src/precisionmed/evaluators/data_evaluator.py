
from precisionmed.schemas.agent_result import (
    EvaluationResult,
)


class DataEvaluator:
    """Evaluate biomedical data tool outputs."""

    def evaluate(
        self,
        action: str,
        results: dict,
    ) -> EvaluationResult:

        checks = {}
        issues = []
        corrective_actions = []

        def check(name, condition, issue, correction):

            checks[name] = bool(condition)

            if not condition:
                issues.append(issue)
                corrective_actions.append(correction)

        if action == "cohort_summary":

            patients = results.get("total_patients", 0)
            samples = results.get("total_samples", 0)

            distribution = results.get(
                "class_distribution", []
            )

            labels = {
                row.get("high_grade")
                for row in distribution
            }

            class_total = sum(
                row.get("patient_count", 0)
                for row in distribution
            )

            check(
                "non_empty_cohort",
                patients > 0 and samples > 0,
                "The cohort is empty.",
                "Inspect the clinical cohort table."
            )

            check(
                "patient_sample_consistency",
                patients == samples,
                "Patient and sample counts differ.",
                "Inspect patient-to-RNA mappings."
            )

            check(
                "valid_target",
                results.get("target") == "high_grade",
                "Unexpected prediction target.",
                "Verify the clinical target definition."
            )

            check(
                "valid_class_distribution",
                labels == {0, 1}
                and class_total == patients
                and all(
                    row.get("patient_count", 0) > 0
                    for row in distribution
                ),
                "Invalid binary class distribution.",
                "Validate high_grade labels."
            )

        elif action == "clinical_summary":

            summary = results.get("summary", {})

            total = summary.get("total_records", 0)

            check(
                "non_empty_clinical_data",
                total > 0,
                "No clinical records returned.",
                "Inspect clinical_cohort."
            )

            check(
                "unique_identifiers",
                total > 0
                and total
                == summary.get("unique_patients")
                == summary.get("unique_samples"),
                "Duplicate patient or sample identifiers.",
                "Review clinical cohort identifiers."
            )

            for field in [
                "missing_case_ids",
                "missing_file_ids",
                "missing_high_grade",
                "invalid_labels",
            ]:

                check(
                    field,
                    summary.get(field) == 0,
                    f"Clinical integrity check failed: {field}",
                    f"Inspect and correct {field}."
                )

        elif action == "data_quality":

            check(
                "etl_success",
                results.get("status") == "success",
                "Latest ETL run was not successful.",
                "Inspect the ETL report."
            )

            for field in [
                "expression_validation",
                "database_validation",
            ]:

                check(
                    field,
                    results.get(field, {}).get("passed")
                    is True,
                    f"{field} did not pass.",
                    "Resolve the underlying validation errors."
                )

        elif action == "gene_annotation":

            annotations = results.get("annotations", [])

            check(
                "gene_found",
                results.get("found") is True
                and bool(annotations),
                "Gene annotation was not found.",
                "Verify the Ensembl gene identifier."
            )

            check(
                "annotation_complete",
                bool(annotations)
                and all(
                    row.get("gene_id")
                    and row.get("gene_name")
                    and row.get("gene_type")
                    for row in annotations
                ),
                "Gene annotation is incomplete.",
                "Inspect the gene annotation table."
            )

        elif action == "gene_expression":

            statistics = results.get("statistics", [])

            labels = {
                row.get("high_grade")
                for row in statistics
            }

            check(
                "expression_found",
                results.get("found") is True
                and bool(statistics),
                "No expression measurements found.",
                "Verify the Ensembl gene identifier."
            )

            check(
                "both_grades_present",
                labels == {0, 1},
                "Expression data is missing a grade group.",
                "Inspect gene expression coverage."
            )

            check(
                "valid_expression_unit",
                results.get("expression_unit") == "TPM",
                "Unexpected expression measurement unit.",
                "Verify expression preprocessing."
            )

            check(
                "valid_expression_statistics",
                bool(statistics)
                and all(
                    row.get("mean_tpm") is not None
                    and row["mean_tpm"] >= 0
                    and row.get("n_patients", 0) > 0
                    and row.get("n_measurements", 0)
                    == row["n_patients"]
                    for row in statistics
                ),
                "Invalid expression statistics.",
                "Inspect expression values and sample mappings."
            )

        else:

            check(
                "supported_action",
                False,
                f"Unsupported evaluation action: {action}",
                "Select a supported data action."
            )

        return EvaluationResult(
            passed=bool(checks) and all(checks.values()),
            checks=checks,
            issues=issues,
            corrective_actions=corrective_actions,
        )
