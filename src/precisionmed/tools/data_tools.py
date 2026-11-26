import duckdb
import json

from .config import DB_PATH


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