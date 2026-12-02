
# from dataclasses import asdict, dataclass
import time
import requests

from precisionmed.schemas.literature import Publication




class LiteratureClient:
    EUROPE_PMC_URL = (
        "https://www.ebi.ac.uk/europepmc/"
        "webservices/rest/search"
    )

    PUBMED_URL = (
        "https://eutils.ncbi.nlm.nih.gov/"
        "entrez/eutils/esearch.fcgi"
    )

    def __init__(self, timeout=(10, 60), retries=2):
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "PrecisionMedAI/0.1 "
                          "(research prototype)"
        })

    def _get(self, url, params):
        for attempt in range(self.retries + 1):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                return response.json()
            except (
                requests.RequestException,
                ValueError,
            ):
                if attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)

    @staticmethod
    def _normalize(record):
        pmid = record.get("pmid")
        doi = record.get("doi")
        year_text = str(record.get("pubYear", ""))

        year = (
            int(year_text)
            if year_text.isdigit()
            else None
        )

        if pmid:
            url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        elif doi:
            url = f"https://doi.org/{doi}"
        else:
            url = ""

        return Publication(
            title=record.get("title") or "",
            abstract=record.get("abstractText") or "",
            authors=record.get("authorString") or "",
            year=year,
            journal=record.get("journalTitle") or "",
            pmid=pmid,
            doi=doi,
            source=record.get("source") or "Europe PMC",
            url=url,
        )

    def search_europe_pmc(self, query, limit=20):
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not 1 <= limit <= 100:
            raise ValueError("Limit must be 1–100")

        data = self._get(
            self.EUROPE_PMC_URL,
            {
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": limit,
            },
        )

        records = data.get("resultList", {}).get(
            "result", []
        )
        return [self._normalize(r) for r in records]

    def search_pubmed(self, query, limit=20):
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not 1 <= limit <= 100:
            raise ValueError("Limit must be 1–100")

        data = self._get(
            self.PUBMED_URL,
            {
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "retmax": limit,
            },
        )
        return data.get(
            "esearchresult", {}
        ).get("idlist", [])




##################################
##############################

if __name__ == "__main__":

    client = LiteratureClient()

    question = "High-grade prostate cancer gene expression"

    publications = client.search_europe_pmc(
        question,
        limit=10,
    )

    print(f"Retrieved publications: {len(publications)}")

    for i, paper in enumerate(publications, start=1):
        print(f"\n{i}. {paper.title}")
        print(f"   PMID: {paper.pmid}")
        print(f"   DOI: {paper.doi}")
        print(f"   Year: {paper.year}")