
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


EXPRESSION_COLUMN = "tpm_unstranded"

GENE_COLUMNS = [
    "gene_id",
    "gene_name",
    "gene_type",
]

REQUIRED_COLUMNS = GENE_COLUMNS + [
    EXPRESSION_COLUMN
]


def read_rna_expression(
    file_path: Path,
) -> pd.DataFrame:
    """Read and validate a GDC RNA-seq file."""

    df = pd.read_csv(
        file_path,
        sep="\t",
        comment="#",
        usecols=REQUIRED_COLUMNS,
    )

    df = df.loc[
        df["gene_id"].str.startswith(
            "ENSG", na=False
        )
    ].copy()

    if df.empty:
        raise ValueError(
            f"No valid genes: {file_path}"
        )

    if df["gene_id"].duplicated().any():
        raise ValueError(
            f"Duplicate genes: {file_path}"
        )

    df[EXPRESSION_COLUMN] = pd.to_numeric(
        df[EXPRESSION_COLUMN],
        errors="raise",
    )

    values = df[EXPRESSION_COLUMN].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError(
            f"Invalid expression: {file_path}"
        )

    if (values < 0).any():
        raise ValueError(
            f"Negative TPM: {file_path}"
        )

    return df.set_index("gene_id")


def build_expression_matrix(
    cohort: pd.DataFrame,
    expression_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct a sample-by-gene TPM matrix."""

    required = {"file_id", "file_name"}

    if not required.issubset(cohort.columns):
        raise ValueError(
            "Missing cohort columns"
        )

    if cohort.empty:
        raise ValueError("Empty cohort")

    if cohort[list(required)].isna().any().any():
        raise ValueError("Missing RNA identifiers")

    if not cohort["file_id"].is_unique:
        raise ValueError("Duplicate RNA files")

    paths = [
        expression_dir / file_id / file_name
        for file_id, file_name in zip(
            cohort["file_id"],
            cohort["file_name"],
        )
    ]

    missing = [
        path for path in paths
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} RNA files missing. "
            f"First missing file: {missing[0]}"
        )

    reference = read_rna_expression(paths[0])
    reference_genes = reference.index

    annotations = reference[
        ["gene_name", "gene_type"]
    ]

    values = np.empty(
        (len(cohort), len(reference_genes)),
        dtype=np.float32,
    )

    for i, path in enumerate(
        tqdm(paths, desc="Processing RNA files")
    ):
        sample = read_rna_expression(path)

        missing_genes = reference_genes.difference(
            sample.index
        )

        extra_genes = sample.index.difference(
            reference_genes
        )

        if len(missing_genes) or len(extra_genes):
            raise ValueError(
                f"Gene mismatch: {path}"
            )

        sample = sample.reindex(reference_genes)

        if not sample[
            ["gene_name", "gene_type"]
        ].equals(annotations):
            raise ValueError(
                f"Annotation mismatch: {path}"
            )

        values[i] = sample[
            EXPRESSION_COLUMN
        ].to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError("Invalid matrix values")

    tpm_sums = values.sum(
        axis=1, dtype=np.float64
    )

    if not np.isclose(
        tpm_sums,
        1_000_000,
        rtol=0.001,
        atol=0,
    ).all():
        raise ValueError(
            "TPM normalization failed"
        )

    matrix = pd.DataFrame(
        values,
        index=pd.Index(
            cohort["file_id"],
            name="file_id",
        ),
        columns=reference_genes,
    )

    matrix.columns.name = None

    return matrix, annotations.reset_index()


def save_expression_data(
    matrix: pd.DataFrame,
    annotations: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Persist molecular datasets as Parquet."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    matrix.to_parquet(
        output_dir / "expression_matrix.parquet",
        compression="zstd",
        index=True,
    )

    annotations.to_parquet(
        output_dir / "gene_annotations.parquet",
        compression="zstd",
        index=False,
    )
