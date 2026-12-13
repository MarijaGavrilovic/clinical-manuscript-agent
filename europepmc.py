"""Europe PMC search over open-access full texts (journal articles and preprints).

Europe PMC indexes PubMed, PMC and preprint servers such as medRxiv and bioRxiv.
Only records with an open-access full text in PMC (a PMCID) can be extracted,
because full-text JATS XML is what the identity checks in document_parser run on.
"""
import re
from dataclasses import dataclass

from literature_search import get, normalize_doi
from models import Paper

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"


@dataclass
class SearchHit:
    paper: Paper
    journal: str = ""
    pub_types: str = ""
    abstract: str = ""


def build_query(query: str, open_access_only: bool = True) -> str:
    query = query.strip()
    if not query:
        raise ValueError("Empty search query")
    if open_access_only:
        return f"({query}) AND OPEN_ACCESS:y AND HAS_FT:y AND IN_EPMC:y"
    return query


def _hit_from_result(r: dict) -> SearchHit:
    doi = normalize_doi(r.get("doi") or "")
    pmcid = r.get("pmcid") or ""
    pmid = r.get("pmid") or ""
    authors = [a.strip() for a in (r.get("authorString") or "").rstrip(".").split(",") if a.strip()]
    source = r.get("source", "MED")
    url = (f"https://europepmc.org/article/PMC/{pmcid}" if pmcid
           else f"https://europepmc.org/article/{source}/{r.get('id', '')}")
    paper = Paper(uid=f"EPMC:{pmcid or source + ':' + str(r.get('id', ''))}",
                  title=re.sub(r"<[^>]+>", "", r.get("title") or "").strip(),
                  authors=authors, year=str(r.get("pubYear") or ""), doi=doi,
                  pmid=pmid, pmcid=pmcid, url=url, provider="Europe PMC")
    journal = ((r.get("journalInfo") or {}).get("journal") or {}).get("title", "") \
        or r.get("bookOrReportDetails", {}).get("publisher", "")
    if source == "PPR":
        journal = journal or "Preprint"
    pub_types = ", ".join((r.get("pubTypeList") or {}).get("pubType", []) or [])
    abstract = re.sub(r"<[^>]+>", " ", r.get("abstractText") or "")
    return SearchHit(paper=paper, journal=journal, pub_types=pub_types,
                     abstract=" ".join(abstract.split()))


def search_open_access(query: str, limit: int = 10, open_access_only: bool = True) -> list[SearchHit]:
    """Search Europe PMC. Europe PMC query syntax works, e.g.
    'semaglutide AND "heart failure" AND PUB_TYPE:"Randomized Controlled Trial"'."""
    data = get(f"{EPMC}/search", {
        "query": build_query(query, open_access_only), "format": "json",
        "resultType": "core", "pageSize": max(1, min(int(limit), 50)),
        "sort": "RELEVANCE",
    })
    return [_hit_from_result(r) for r in data.get("resultList", {}).get("result", [])]


def fetch_fulltext_xml(pmcid: str) -> bytes:
    if not re.fullmatch(r"PMC\d+", pmcid or ""):
        raise ValueError(f"Not a PMCID: {pmcid!r}")
    return get(f"{EPMC}/{pmcid}/fullTextXML", as_json=False)
