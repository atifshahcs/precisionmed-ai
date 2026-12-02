
import json
from pathlib import Path
import os
from precisionmed.retrieval.semantic_search import ScientificRetriever


def main():
    literature_dir = Path("./data/interim/literature")

    with open(literature_dir / "publications.json") as f:
        publications = json.load(f)

    retriever = ScientificRetriever()

    count = retriever.build_index(publications)
    print(f"Indexed {count} publications")

    retriever.store.save(literature_dir / "index")

    question = (
        "Which genes are associated with high-grade "
        "prostate cancer and aggressive tumor progression?"
    )

    # print("Current directory:",os.getcwd())
    results = retriever.retrieve(question, top_k=5)

    for rank, paper in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Title:", paper["title"])
        print("PMID:", paper.get("pmid"))
        print("DOI:", paper.get("doi"))
        print(
            "Similarity:",
            round(paper["similarity_score"], 4)
        )


if __name__ == "__main__":
    main()
