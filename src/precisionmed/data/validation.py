
from dataclasses import dataclass, field, asdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


class DataValidationError(RuntimeError):
    """Raised when biomedical data validation fails."""


@dataclass
class ValidationReport:

    checks: dict[str, bool] = field(
        default_factory=dict
    )

    metrics: dict = field(
        default_factory=dict
    )

    errors: list[str] = field(
        default_factory=list
    )

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(
            self.checks.values()
        )

    def add_check(
        self,
        name: str,
        condition: bool,
        message: str,
    ) -> None:

        self.checks[name] = bool(condition)

        if not condition:
            self.errors.append(message)

    def to_dict(self) -> dict:

        return {
            **asdict(self),
            "passed": self.passed,
        }

    def raise_if_failed(self) -> None:

        if not self.passed:
            raise DataValidationError(
                "\n".join(self.errors)
                or "No validation checks executed"
            )


def validate_expression_matrix(
    matrix: pd.DataFrame,
    annotations: pd.DataFrame,
    cohort: pd.DataFrame,
) -> ValidationReport:
    """Validate the wide molecular dataset."""

    report = ValidationReport()

    n_samples, n_genes = matrix.shape

    values = matrix.to_numpy(
        dtype=np.float32
    )

    report.metrics.update({
        "samples": n_samples,
        "genes": n_genes,
        "measurements": n_samples * n_genes,
    })

    report.add_check(
        "non_empty_matrix",
        n_samples > 0 and n_genes > 0,
        "Expression matrix is empty",
    )

    report.add_check(
        "unique_samples",
        matrix.index.is_unique,
        "Duplicate expression sample IDs",
    )

    report.add_check(
        "unique_genes",
        matrix.columns.is_unique,
        "Duplicate expression gene IDs",
    )

    report.add_check(
        "valid_cohort_identifiers",
        cohort[["case_id", "file_id"]]
        .notna().all().all()
        and cohort["case_id"].is_unique
        and cohort["file_id"].is_unique,
        "Invalid or duplicate cohort identifiers",
    )

    report.add_check(
        "cohort_sample_match",
        len(matrix) == len(cohort)
        and set(matrix.index)
        == set(cohort["file_id"]),
        "Expression samples do not match cohort",
    )

    report.add_check(
        "gene_annotation_match",
        annotations["gene_id"].is_unique
        and len(annotations) == n_genes
        and set(matrix.columns)
        == set(annotations["gene_id"]),
        "Gene annotations do not match matrix",
    )

    report.add_check(
        "finite_expression",
        np.isfinite(values).all(),
        "Non-finite expression values detected",
    )

    report.add_check(
        "non_negative_expression",
        (values >= 0).all(),
        "Negative expression values detected",
    )

    tpm_sums = values.sum(
        axis=1,
        dtype=np.float64,
    )

    valid_tpm = np.isclose(
        tpm_sums,
        1_000_000,
        rtol=0.001,
        atol=0,
    )

    report.add_check(
        "tpm_normalization",
        valid_tpm.all(),
        "TPM normalization failed",
    )

    if values.size:

        report.metrics.update({
            "zero_fraction": float(
                (values == 0).mean()
            ),
            "all_zero_genes": int(
                (values == 0).all(axis=0).sum()
            ),
            "valid_tpm_samples": int(
                valid_tpm.sum()
            ),
            "invalid_tpm_samples": int(
                (~valid_tpm).sum()
            ),
        })

    return report


def validate_database(
    db_path: Path,
    expected_samples: int,
    expected_genes: int,
) -> ValidationReport:
    """Validate the persisted DuckDB database."""

    report = ValidationReport()

    with duckdb.connect(
        str(db_path),
        read_only=True,
    ) as con:

        def scalar(sql: str, params=None):

            return con.execute(
                sql,
                params or [],
            ).fetchone()[0]

        # 1. Table counts
        tables = [
            "clinical_patients",
            "clinical_cohort",
            "rna_samples",
            "gene_annotations",
            "gene_expression",
        ]

        counts = {
            table: scalar(
                f"SELECT COUNT(*) FROM {table}"
            )
            for table in tables
        }

        report.metrics["table_counts"] = counts

        report.add_check(
            "cohort_count",
            counts["clinical_cohort"]
            == expected_samples,
            "Unexpected clinical cohort size",
        )

        report.add_check(
            "annotation_count",
            counts["gene_annotations"]
            == expected_genes,
            "Unexpected gene annotation count",
        )

        report.add_check(
            "expression_count",
            counts["gene_expression"]
            == expected_samples * expected_genes,
            "Unexpected expression record count",
        )

        # 2. Primary identifier checks
        for table, column in [
            ("clinical_patients", "case_id"),
            ("clinical_cohort", "case_id"),
            ("clinical_cohort", "file_id"),
            ("rna_samples", "file_id"),
            ("gene_annotations", "gene_id"),
        ]:

            invalid = scalar(f"""
                SELECT
                    COUNT(*) - COUNT(DISTINCT {column})
                FROM {table}
            """)

            report.add_check(
                f"unique_{table}_{column}",
                invalid == 0,
                f"Duplicate or null IDs in {table}.{column}",
            )

        # DEBUG: Inspect clinical database tables
        # for table in ["clinical_patients", "clinical_cohort"]:

        #     print(f"\n{'=' * 60}")
        #     print(f"TABLE: {table}")
        #     print("=" * 60)

        #     print("\nSchema:")
        #     print(
        #         con.execute(
        #             f"DESCRIBE {table}"
        #         ).df().to_string(index=False)
        #     )

        #     print("\nTarget distribution:")
        #     print(
        #         con.execute(f"""
        #             SELECT
        #                 high_grade,
        #                 typeof(high_grade) AS dtype,
        #                 COUNT(*) AS total
        #             FROM {table}
        #             GROUP BY high_grade
        #             ORDER BY high_grade
        #         """).df().to_string(index=False)
        #     )

        #     print("\nSample clinical records:")
        #     print(
        #         con.execute(f"""
        #             SELECT
        #                 case_id,
        #                 patient_barcode,
        #                 gleason_score,
        #                 high_grade
        #             FROM {table}
        #             LIMIT 5
        #         """).df().to_string(index=False)
        #     )
        # DEBUG ENDS:


        # 3. Clinical target validation
        invalid_labels = scalar("""
            SELECT COUNT(*)
            FROM clinical_cohort
            WHERE high_grade IS NULL
            OR high_grade NOT IN (0, 1)
        """)

        report.add_check(
            "valid_clinical_target",
            invalid_labels == 0,
            "Invalid Gleason-based target labels",
        )

        class_counts = con.execute("""
            SELECT high_grade, COUNT(*)
            FROM clinical_cohort
            GROUP BY high_grade
            ORDER BY high_grade
        """).fetchall()

        target_distribution = dict(class_counts)

        report.metrics["class_distribution"] = {
            str(label): count
            for label, count in class_counts
        }

        report.add_check(
            "both_target_classes_present",
            set(target_distribution.keys()) == {0, 1},
            "Both target classes must be present",
        )

        # 4. Patient-to-cohort relationship
        invalid_patients = scalar("""
            SELECT COUNT(*)
            FROM clinical_cohort AS c
            LEFT JOIN clinical_patients AS p
                ON c.case_id = p.case_id
            WHERE p.case_id IS NULL
            OR c.patient_barcode IS DISTINCT FROM p.patient_barcode
            OR c.high_grade IS DISTINCT FROM p.high_grade
            OR c.gleason_score IS DISTINCT FROM p.gleason_score
        """)

        # DEBUG:
        # print("\nInvalid patient mappings:", invalid_patients)

        # print(
        #     con.execute("""
        #         SELECT
        #             c.case_id,
        #             p.case_id AS patient_case_id,
        #             c.patient_barcode AS cohort_barcode,
        #             p.patient_barcode AS patient_barcode,
        #             c.high_grade AS cohort_label,
        #             p.high_grade AS patient_label,
        #             c.gleason_score AS cohort_gleason,
        #             p.gleason_score AS patient_gleason
        #         FROM clinical_cohort AS c
        #         LEFT JOIN clinical_patients AS p
        #             ON c.case_id = p.case_id
        #         WHERE p.case_id IS NULL
        #         OR c.patient_barcode IS DISTINCT FROM p.patient_barcode
        #         OR c.high_grade IS DISTINCT FROM p.high_grade
        #         OR c.gleason_score IS DISTINCT FROM p.gleason_score
        #         LIMIT 10
        #     """).df().to_string(index=False)
        # )
        # DEBUG ENDS:

        report.metrics["invalid_patient_mappings"] = invalid_patients

        report.add_check(
            "patient_cohort_relationship",
            invalid_patients == 0,
            "Invalid clinical patient mapping",
        )

        # 5. Patient-to-RNA relationship
        invalid_samples = scalar("""
            SELECT COUNT(*)
            FROM clinical_cohort AS c
            WHERE NOT EXISTS (
                SELECT 1
                FROM rna_samples AS r
                WHERE r.file_id = c.file_id
                  AND r.case_id = c.case_id
                  AND r.file_name = c.file_name
                  AND r.sample_code = '01'
            )
        """)

        report.add_check(
            "rna_cohort_relationship",
            invalid_samples == 0,
            "Invalid primary-tumor RNA mapping",
        )

        # 6. Expression value integrity
        invalid_expression = scalar("""
            SELECT COUNT(*)
            FROM gene_expression
            WHERE tpm IS NULL
               OR tpm < 0
               OR NOT isfinite(tpm)
        """)

        report.add_check(
            "valid_expression_values",
            invalid_expression == 0,
            "Invalid TPM values in database",
        )

        # 7. Orphan expression samples
        orphan_samples = scalar("""
            SELECT COUNT(*)
            FROM gene_expression AS e
            WHERE NOT EXISTS (
                SELECT 1
                FROM clinical_cohort AS c
                WHERE e.file_id = c.file_id
            )
        """)

        report.add_check(
            "no_orphan_samples",
            orphan_samples == 0,
            "Expression records have unknown samples",
        )

        # 8. Orphan gene identifiers
        orphan_genes = scalar("""
            SELECT COUNT(*)
            FROM gene_expression AS e
            WHERE NOT EXISTS (
                SELECT 1
                FROM gene_annotations AS g
                WHERE e.gene_id = g.gene_id
            )
        """)

        report.add_check(
            "no_orphan_genes",
            orphan_genes == 0,
            "Expression records have unknown genes",
        )

        # 9. Complete expression profiles
        incomplete_samples = scalar("""
            SELECT COUNT(*)
            FROM (
                SELECT file_id
                FROM gene_expression
                GROUP BY file_id
                HAVING COUNT(*) != ?
                    OR COUNT(DISTINCT gene_id) != ?
            )
        """, [expected_genes, expected_genes])

        report.add_check(
            "complete_gene_profiles",
            incomplete_samples == 0,
            "Incomplete or duplicate gene profiles",
        )

        distinct_samples = scalar("""
            SELECT COUNT(DISTINCT file_id)
            FROM gene_expression
        """)

        report.add_check(
            "all_samples_present",
            distinct_samples == expected_samples,
            "Missing expression samples",
        )

        # 10. Persisted TPM normalization
        invalid_tpm = scalar("""
            SELECT COUNT(*)
            FROM (
                SELECT
                    file_id,
                    SUM(CAST(tpm AS DOUBLE)) AS total_tpm
                FROM gene_expression
                GROUP BY file_id
                HAVING ABS(total_tpm - 1000000) > 1000
            )
        """)

        report.add_check(
            "database_tpm_normalization",
            invalid_tpm == 0,
            "Persisted TPM normalization failed",
        )

        report.metrics.update({
            "invalid_labels": invalid_labels,
            "invalid_expression": invalid_expression,
            "orphan_samples": orphan_samples,
            "orphan_genes": orphan_genes,
            "incomplete_samples": incomplete_samples,
            "invalid_tpm_samples": invalid_tpm,
        })

    return report
