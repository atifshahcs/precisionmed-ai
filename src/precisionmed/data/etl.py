
import argparse
import json
import logging
import os
import time
import uuid

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from precisionmed.data.expression import (
    build_expression_matrix,
    save_expression_data,
)

from precisionmed.data.database import (
    build_database,
)

from precisionmed.data.validation import (
    validate_expression_matrix,
    validate_database,
)


logger = logging.getLogger(__name__)


def run_etl(
    project_root: Path,
    rebuild_expression: bool = False,
    batch_size: int = 2000,
) -> dict:
    """Execute the biomedical ETL pipeline."""

    start_time = time.perf_counter()

    project_root = project_root.resolve()

    raw_dir = project_root / "data/raw/tcga_prad"
    processed_dir = project_root / "data/processed"
    database_dir = project_root / "data/database"

    report_dir = (
        project_root / "reports/data_quality"
    )

    database_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    db_path = (
        database_dir / "precisionmed.duckdb"
    )

    run_id = uuid.uuid4().hex

    temp_db_path = database_dir / (
        f"precisionmed_{run_id}.tmp.duckdb"
    )

    report_path = (
        report_dir / "etl_report.json"
    )

    report = {
        "run_id": run_id,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "rebuild_expression": rebuild_expression,
        "status": "running",
    }

    try:

        # STEP 1: Load clinical cohort
        logger.info("Loading clinical cohort")

        cohort = pd.read_csv(
            processed_dir / "clinical_cohort.csv",
            dtype={
                "case_id": "string",
                "file_id": "string",
                "file_name": "string",
            },
        )

        logger.info(
            "Clinical cohort: %s patients",
            len(cohort),
        )

        # STEP 2: Prepare molecular data
        if rebuild_expression:

            logger.info(
                "Rebuilding RNA expression matrix"
            )

            matrix, annotations = (
                build_expression_matrix(
                    cohort=cohort,
                    expression_dir=(
                        raw_dir / "expression"
                    ),
                )
            )

        else:

            logger.info(
                "Loading existing Parquet datasets"
            )

            matrix = pd.read_parquet(
                processed_dir
                / "expression_matrix.parquet"
            )

            annotations = pd.read_parquet(
                processed_dir
                / "gene_annotations.parquet"
            )

        # STEP 3: Validate molecular data
        logger.info(
            "Validating expression matrix"
        )

        matrix_report = validate_expression_matrix(
            matrix,
            annotations,
            cohort,
        )

        report["expression_validation"] = (
            matrix_report.to_dict()
        )

        matrix_report.raise_if_failed()

        if rebuild_expression:

            save_expression_data(
                matrix,
                annotations,
                processed_dir,
            )

        # STEP 4: Build temporary database
        logger.info(
            "Building temporary DuckDB database"
        )

        build_database(
            db_path=temp_db_path,
            processed_dir=processed_dir,
            matrix=matrix,
            batch_size=batch_size,
        )

        # STEP 5: Validate persisted database
        logger.info(
            "Validating DuckDB database"
        )

        database_report = validate_database(
            db_path=temp_db_path,
            expected_samples=matrix.shape[0],
            expected_genes=matrix.shape[1],
        )

        report["database_validation"] = (
            database_report.to_dict()
        )

        database_report.raise_if_failed()

        # STEP 6: Publish validated database
        os.replace(
            temp_db_path,
            db_path,
        )

        report["database_path"] = str(db_path)

        report["database_size_mb"] = round(
            db_path.stat().st_size / 1024**2,
            2,
        )

        report["status"] = "success"

        logger.info(
            "ETL completed successfully"
        )

    except Exception as exc:

        report["status"] = "failed"
        report["error"] = str(exc)

        logger.exception("ETL pipeline failed")

        raise

    finally:

        report["duration_seconds"] = round(
            time.perf_counter() - start_time,
            2,
        )

        # Remove failed temporary databases
        temp_db_path.unlink(missing_ok=True)

        Path(
            str(temp_db_path) + ".wal"
        ).unlink(missing_ok=True)

        # Save the report even when validation fails
        with report_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                report,
                f,
                indent=4,
                allow_nan=False,
            )

        logger.info(
            "ETL report saved: %s",
            report_path,
        )

    return report


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="PrecisionMed AI ETL pipeline"
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root directory",
    )

    parser.add_argument(
        "--rebuild-expression",
        action="store_true",
        help="Reprocess raw RNA-seq files",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Number of genes per loading batch",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    report = run_etl(
        project_root=args.project_root,
        rebuild_expression=args.rebuild_expression,
        batch_size=args.batch_size,
    )

    print(
        json.dumps(
            report,
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
