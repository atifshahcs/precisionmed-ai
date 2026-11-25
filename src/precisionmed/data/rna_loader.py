
from pathlib import Path
import pandas as pd


def discover_rna_files(directory: Path) -> list[Path]:
    """Discover RNA quantification TSV files."""
    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    return sorted(directory.rglob("*.tsv"))


def load_rna_sample(path: Path) -> pd.DataFrame:
    """Load a GDC RNA quantification TSV."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        sep="\t",
        comment="#"
    )


def inspect_rna_sample(path: Path) -> dict:
    """Return basic schema and missingness."""
    df = load_rna_sample(path)

    return {
        "file": str(path),
        "rows": len(df),
        "columns": df.columns.tolist(),
        "missing_values": df.isna().sum().to_dict()
    }
