import duckdb
import json

from .config import DB_PATH
from .config import DB_PATH, ETL_REPORT_PATH


def _query(sql: str, params=None) -> list[dict]:
    """Execute a read-only database query."""

    with duckdb.connect(
        str(DB_PATH),
        read_only=True
    ) as con:

        df = con.execute(
            sql, params or []
        ).df()

    return json.loads(
        df.to_json(orient="records")
    )


def get_cohort_summary() -> dict:
    """Return clinical cohort and target distribution."""

    summary = _query("""
        SELECT
            COUNT(DISTINCT case_id) AS total_patients,
            COUNT(DISTINCT file_id) AS total_samples
        FROM clinical_cohort
    """)[0]

    distribution = _query("""
        SELECT
            high_grade,
            COUNT(DISTINCT case_id) AS patient_count
        FROM clinical_cohort
        GROUP BY high_grade
        ORDER BY high_grade
    """)

    return {
        "dataset": "TCGA-PRAD",
        "target": "high_grade",
        **summary,
        "class_distribution": distribution
    }


def get_gene_annotation(gene_id: str) -> dict:
    """Retrieve annotation for an Ensembl gene ID."""

    stable_id = gene_id.strip().split(".")[0]

    records = _query("""
        SELECT DISTINCT
            gene_id,
            gene_name,
            gene_type
        FROM gene_annotations
        WHERE split_part(gene_id, '.', 1) = ?
    """, [stable_id])

    return {
        "query": gene_id,
        "found": bool(records),
        "annotations": records
    }


def get_gene_expression_summary(gene_id: str) -> dict:
    """Summarize gene expression by cancer grade."""

    stable_id = gene_id.split(".")[0]

    records = _query("""
        SELECT
            c.high_grade,
            COUNT(DISTINCT c.case_id) AS n_patients,
            COUNT(e.tpm) AS n_measurements,
            AVG(e.tpm) AS mean_tpm,
            MEDIAN(e.tpm) AS median_tpm,
            STDDEV_SAMP(e.tpm) AS std_tpm,
            MIN(e.tpm) AS min_tpm,
            MAX(e.tpm) AS max_tpm
        FROM gene_expression e
        JOIN clinical_cohort c
            ON e.file_id = c.file_id
        WHERE split_part(e.gene_id, '.', 1) = ?
        GROUP BY c.high_grade
        ORDER BY c.high_grade
    """, [stable_id])

    return {
        "gene_id": gene_id,
        "expression_unit": "TPM",
        "scope": "full_clinical_cohort",
        "found": bool(records),
        "statistics": records
    }

def get_data_quality_report() -> dict:
    """Retrieve validation results from the latest ETL run."""

    if not ETL_REPORT_PATH.is_file():
        raise FileNotFoundError(
            f"ETL report not found: {ETL_REPORT_PATH}"
        )

    with ETL_REPORT_PATH.open(
        "r", encoding="utf-8"
    ) as f:
        report = json.load(f)

    return {
        "dataset": "TCGA-PRAD",
        "source": "etl_report.json",
        "run_id": report.get("run_id"),
        "timestamp": report.get("timestamp"),
        "status": report.get("status"),
        "expression_validation": report.get(
            "expression_validation", {}
        ),
        "database_validation": report.get(
            "database_validation", {}
        ),
        "error": report.get("error"),
        "limitation": (
            "Historical ETL validation results; "
            "not a live database integrity check."
        )
    }


def get_clinical_summary() -> dict:
    """Return clinical statistics and completeness."""

    summary = _query("""
        SELECT
            COUNT(*) AS total_records,
            COUNT(DISTINCT case_id) AS unique_patients,
            COUNT(DISTINCT file_id) AS unique_samples,

            COUNT(*) - COUNT(case_id)
                AS missing_case_ids,

            COUNT(*) - COUNT(file_id)
                AS missing_file_ids,

            COUNT(*) - COUNT(age)
                AS missing_age,

            COUNT(*) - COUNT(gleason_score)
                AS missing_gleason_score,

            COUNT(*) - COUNT(high_grade)
                AS missing_high_grade,

            COUNT(*) FILTER (
                WHERE high_grade IS NOT NULL
                AND high_grade NOT IN (0, 1)
            ) AS invalid_labels,

            AVG(age) AS mean_age,
            MEDIAN(age) AS median_age,
            MIN(age) AS min_age,
            MAX(age) AS max_age

        FROM clinical_cohort
    """)[0]

    grade_distribution = _query("""
        SELECT
            gleason_score,
            COUNT(DISTINCT case_id) AS patient_count
        FROM clinical_cohort
        GROUP BY gleason_score
        ORDER BY gleason_score
    """)

    return {
        "dataset": "TCGA-PRAD",
        "scope": "full_clinical_cohort",
        "summary": summary,
        "gleason_distribution": grade_distribution
    }
