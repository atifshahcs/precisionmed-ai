
import json
from pathlib import Path

from precisionmed.retrieval.literature_client import (
    LiteratureClient,
)

OUTPUT_DIR = Path("data/interim/literature")


def search_literature(
    query: str,
    limit: int = 20,
) -> list[dict]:
    """Search and normalize scientific publications."""
    client = LiteratureClient()
    publications = client.search_europe_pmc(
        query=query,
        limit=limit,
    )
    return [paper.to_dict() for paper in publications]


def save_publications(
    publications: list[dict],
    filename: str = "publications.json",
) -> Path:
    """Save publication records for downstream indexing."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    path = OUTPUT_DIR / Path(filename).name
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            publications,
            f,
            indent=2,
            ensure_ascii=False,
        )
    return path


if __name__ == "__main__":
    query = (
        '("prostate cancer" OR "prostatic neoplasms") '
        'AND ("Gleason" OR "high grade") '
        'AND ("gene expression" OR transcriptomics)'
    )

    papers = search_literature(query, limit=20)
    output_path = save_publications(papers)

    print(f"Retrieved {len(papers)} publications")
    print(f"Saved to: {output_path}")

    for paper in papers[:5]:
        print(
            paper["year"],
            paper["title"],
            paper["pmid"],
        )
