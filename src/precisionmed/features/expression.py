import duckdb
import pandas as pd

from precisionmed.config import (
    DB_PATH,
    EXPRESSION_PATH,
    SPLIT_PATH,
)


def load_clinical_cohort() -> pd.DataFrame:
    """Load the validated clinical cohort."""

    with duckdb.connect(
        str(DB_PATH),
        read_only=True
    ) as con:

        cohort = con.execute("""
            SELECT
                file_id,
                case_id,
                high_grade
            FROM clinical_cohort
        """).df()

    if cohort["high_grade"].isna().any():
        raise ValueError("Missing clinical labels")

    if not cohort["high_grade"].isin([0, 1]).all():
        raise ValueError("Invalid clinical labels")

    cohort["high_grade"] = (
        cohort["high_grade"].astype(int)
    )

    if not cohort["case_id"].is_unique:
        raise ValueError("Duplicate patients")

    if not cohort["file_id"].is_unique:
        raise ValueError("Duplicate samples")

    return cohort


def load_expression_matrix() -> pd.DataFrame:
    """Load the original TPM expression matrix."""

    if EXPRESSION_PATH.exists():

        X = pd.read_parquet(EXPRESSION_PATH)

        if "file_id" in X.columns:
            X = X.set_index("file_id")

    else:

        with duckdb.connect(
            str(DB_PATH),
            read_only=True
        ) as con:

            expression = con.execute("""
                SELECT
                    e.file_id,
                    e.gene_id,
                    e.tpm
                FROM gene_expression e
                INNER JOIN clinical_cohort c
                    ON e.file_id = c.file_id
            """).df()

        X = expression.pivot(
            index="file_id",
            columns="gene_id",
            values="tpm"
        )

    X.index.name = "file_id"

    if not X.index.is_unique:
        raise ValueError("Duplicate sample IDs")

    if not X.columns.is_unique:
        raise ValueError("Duplicate gene IDs")

    return X


def load_saved_split() -> pd.DataFrame:
    """Load the original Week 1 patient split."""

    split = pd.read_csv(SPLIT_PATH)

    if set(split["split"]) != {"train", "test"}:
        raise ValueError("Invalid split labels")

    if not split["case_id"].is_unique:
        raise ValueError("Duplicate patient IDs")

    if not split["file_id"].is_unique:
        raise ValueError("Duplicate file IDs")

    return split


def load_ml_datasets() -> dict:
    """Reconstruct the original train/test datasets."""

    X = load_expression_matrix()
    cohort = load_clinical_cohort()
    split = load_saved_split()

    if not (
        set(X.index)
        == set(cohort["file_id"])
        == set(split["file_id"])
    ):
        raise ValueError("Sample identifiers mismatch")

    mapping = split.merge(
        cohort,
        on="file_id",
        suffixes=("_split", "_cohort"),
        validate="one_to_one"
    )

    if not (
        mapping["case_id_split"]
        == mapping["case_id_cohort"]
    ).all():
        raise ValueError("Patient identifiers mismatch")

    cohort = cohort.set_index("file_id")

    train_ids = split.loc[
        split["split"] == "train", "file_id"
    ].tolist()

    test_ids = split.loc[
        split["split"] == "test", "file_id"
    ].tolist()

    return {
        "X_train": X.loc[train_ids],
        "X_test": X.loc[test_ids],
        "y_train": cohort.loc[train_ids, "high_grade"],
        "y_test": cohort.loc[test_ids, "high_grade"],
    }