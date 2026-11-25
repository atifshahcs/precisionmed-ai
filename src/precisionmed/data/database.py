
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


logger = logging.getLogger(__name__)


CSV_TABLES = {
    "clinical_patients": "clinical_patients.csv",
    "clinical_cohort": "clinical_cohort.csv",
    "rna_samples": "rna_sample_metadata.csv",
}


CLINICAL_TYPES = {
    "age": "DOUBLE",
    "gleason_score": "INTEGER",
    "primary_pattern": "INTEGER",
    "secondary_pattern": "INTEGER",
    "high_grade": "INTEGER",
}



def load_clinical_tables(
    con: duckdb.DuckDBPyConnection,
    processed_dir: Path,
) -> None:
    """Load clinical and RNA metadata CSV files into DuckDB."""

    csv_tables = {
        "clinical_patients": "clinical_patients.csv",
        "clinical_cohort": "clinical_cohort.csv",
        "rna_samples": "rna_sample_metadata.csv",
    }

    for table_name, filename in csv_tables.items():

        file_path = processed_dir / filename

        if not file_path.is_file():
            raise FileNotFoundError(
                f"CSV file not found: {file_path}"
            )

        con.execute(
            f"""
            CREATE OR REPLACE TABLE {table_name} AS
            SELECT *
            FROM read_csv_auto(
                ?,
                all_varchar = true
            )
            """,
            [str(file_path.resolve())],
        )

        count = con.execute(
            f"SELECT COUNT(*) FROM {table_name}"
        ).fetchone()[0]

        logger.info(
            "%s: %s rows",
            table_name,
            count,
        )


def assign_clinical_types(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Assign appropriate data types to clinical columns."""

    for table_name in [
        "clinical_patients",
        "clinical_cohort",
    ]:

        for column, dtype in CLINICAL_TYPES.items():

            if column in [
                "primary_pattern",
                "secondary_pattern",
            ]:
                expression = f"""
                    TRIM(
                        REPLACE(
                            {column},
                            'Pattern ',
                            ''
                        )
                    )
                """
            else:
                expression = column

            # Prevent invalid or fractional values from
            # silently becoming integer clinical labels.
            if dtype == "INTEGER":

                invalid = con.execute(f"""
                    SELECT COUNT(*)
                    FROM {table_name}
                    WHERE {column} IS NOT NULL
                      AND (
                          TRY_CAST({expression} AS DOUBLE) IS NULL
                          OR NOT isfinite(
                              TRY_CAST({expression} AS DOUBLE)
                          )
                          OR TRY_CAST({expression} AS DOUBLE)
                             != TRUNC(
                                 TRY_CAST({expression} AS DOUBLE)
                             )
                      )
                """).fetchone()[0]

                if invalid > 0:
                    raise ValueError(
                        f"{table_name}.{column}: "
                        f"{invalid} invalid integer values"
                    )

            con.execute(f"""
                ALTER TABLE {table_name}
                ALTER COLUMN {column}
                SET DATA TYPE {dtype}
                USING CAST({expression} AS {dtype})
            """)

            logger.info(
                "%s.%s converted to %s",
                table_name,
                column,
                dtype,
            )

    logger.info("Clinical data types assigned successfully")

def load_gene_annotations(
    con: duckdb.DuckDBPyConnection,
    processed_dir: Path,
) -> None:
    """Load gene annotations from Parquet."""

    path = processed_dir / "gene_annotations.parquet"

    if not path.is_file():
        raise FileNotFoundError(path)

    con.execute(
        """
        CREATE OR REPLACE TABLE gene_annotations AS
        SELECT *
        FROM read_parquet(?)
        """,
        [str(path.resolve())],
    )

    logger.info("Gene annotations loaded")


def load_gene_expression(
    con: duckdb.DuckDBPyConnection,
    matrix: pd.DataFrame,
    batch_size: int = 2000,
) -> None:
    """Load expression measurements in batches."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if matrix.empty:
        raise ValueError("Expression matrix is empty")

    if not matrix.index.is_unique:
        raise ValueError("Duplicate sample identifiers")

    if not matrix.columns.is_unique:
        raise ValueError("Duplicate gene identifiers")

    con.execute("""
        CREATE OR REPLACE TABLE gene_expression (
            file_id VARCHAR NOT NULL,
            gene_id VARCHAR NOT NULL,
            tpm FLOAT NOT NULL
        )
    """)

    gene_ids = matrix.columns.to_numpy()
    file_ids = matrix.index.to_numpy()

    n_samples, n_genes = matrix.shape

    for start in tqdm(
        range(0, n_genes, batch_size),
        desc="Loading gene expression",
    ):

        end = min(start + batch_size, n_genes)

        batch_genes = gene_ids[start:end]

        batch_values = (
            matrix.iloc[:, start:end]
            .to_numpy(dtype=np.float32)
        )

        batch_df = pd.DataFrame({
            "file_id": np.repeat(
                file_ids,
                len(batch_genes),
            ),
            "gene_id": np.tile(
                batch_genes,
                n_samples,
            ),
            "tpm": batch_values.ravel(),
        })

        con.register(
            "expression_batch",
            batch_df,
        )

        try:
            con.execute("""
                INSERT INTO gene_expression
                SELECT file_id, gene_id, tpm
                FROM expression_batch
            """)
        finally:
            con.unregister("expression_batch")

    logger.info(
        "Loaded %s expression measurements",
        n_samples * n_genes,
    )


def create_analysis_views(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Create reusable biomedical analysis views."""

    con.execute("""
        CREATE OR REPLACE VIEW v_cohort_expression AS

        SELECT
            c.case_id,
            c.patient_barcode,
            c.high_grade,
            c.gleason_score,
            e.file_id,
            e.gene_id,
            g.gene_name,
            g.gene_type,
            e.tpm

        FROM gene_expression AS e

        JOIN clinical_cohort AS c
            ON e.file_id = c.file_id

        JOIN gene_annotations AS g
            ON e.gene_id = g.gene_id
    """)

    con.execute("""
        CREATE OR REPLACE VIEW v_gene_grade_summary AS

        SELECT
            gene_id,
            gene_name,
            gene_type,
            high_grade,
            COUNT(DISTINCT case_id) AS patients,
            AVG(tpm) AS mean_tpm,
            MEDIAN(tpm) AS median_tpm,
            STDDEV_SAMP(tpm) AS std_tpm

        FROM v_cohort_expression

        GROUP BY
            gene_id,
            gene_name,
            gene_type,
            high_grade
    """)

    logger.info("Analysis views created")


def build_database(
    db_path: Path,
    processed_dir: Path,
    matrix: pd.DataFrame,
    batch_size: int = 2000,
) -> None:
    """Build the complete biomedical database."""

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with duckdb.connect(str(db_path)) as con:

        con.execute("BEGIN TRANSACTION")

        try:

            load_clinical_tables(
                con,
                processed_dir,
            )

            # # NEW: Assign numerical clinical data types
            assign_clinical_types(con)

            load_gene_annotations(
                con,
                processed_dir,
            )

            load_gene_expression(
                con,
                matrix,
                batch_size,
            )

            create_analysis_views(con)

            con.execute("COMMIT")

        except Exception:

            con.execute("ROLLBACK")

            logger.exception(
                "Database construction failed"
            )

            raise

        con.execute("CHECKPOINT")

    logger.info(
        "Database constructed: %s",
        db_path,
    )
