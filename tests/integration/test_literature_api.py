
import os
import pytest

from precisionmed.retrieval.literature_client import (
    LiteratureClient,
)


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_API_TESTS") != "1",
    reason="Live API tests are opt-in",
)
def test_europe_pmc_live():
    client = LiteratureClient()
    papers = client.search_europe_pmc(
        "prostate cancer AND gene expression",
        limit=5,
    )

    assert len(papers) > 0
    assert all(p.title for p in papers)


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_API_TESTS") != "1",
    reason="Live API tests are opt-in",
)
def test_pubmed_live():
    client = LiteratureClient()
    pmids = client.search_pubmed(
        "prostate cancer",
        limit=5,
    )

    assert len(pmids) > 0
    assert all(pmid.isdigit() for pmid in pmids)
