
from pathlib import Path
import pandas as pd


def load_clinical_tables(
    directory: Path
) -> dict[str, pd.DataFrame]:
    """Load clinical TSV files into named tables."""
    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    tables = {}

    for path in sorted(directory.rglob("*.tsv")):
        key = str(path.relative_to(directory))
        tables[key] = pd.read_csv(
            path,
            sep="\t",
            low_memory=False
        )

    return tables
