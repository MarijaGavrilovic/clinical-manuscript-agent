"""Offline tests for the agent: network and model calls are replaced by fakes."""
import json
from types import SimpleNamespace

import pytest

import agent as agent_mod
import europepmc
from models import Finding, FindingsBatch

DOI = "10.1000/trial.2024.1"
TITLE = "Drug X versus placebo in heart failure"

EPMC_RESULT = {
    "id": "PMC9999999", "source": "PMC", "pmcid": "PMC9999999", "pmid": "123", "doi": DOI,
    "title": TITLE, "authorString": "Smith J, Jones K.", "pubYear": "2024",
    "journalInfo": {"journal": {"title": "Test Journal"}},
    "pubTypeList": {"pubType": ["Randomized Controlled Trial"]},
    "abstractText": "<h4>Background</h4>We randomized 600 patients.",
}

JATS = f"""<article><front><article-meta>
<article-id pub-id-type="doi">{DOI}</article-id>
<title-group><article-title>{TITLE}</article-title></title-group>
</article-meta></front><body><sec><title>Results</title>
<p>The primary endpoint occurred in 12.1% of the drug group and 16.3% of the placebo group
(hazard ratio 0.72; 95% CI 0.58 to 0.89; P=0.003) among 600 randomized patients.</p>
</sec></body></article>"""

QUOTE = "hazard ratio 0.72; 95% CI 0.58 to 0.89; P=0.003"


def finding(value, statistic, quote=QUOTE):
    return Finding(variable="Primary endpoint", statistic=statistic, value=value, unit="",
                   population="All randomized", table_column="", source_label="[Section 1]",
                   evidence_quote=quote)


class FakeMessages:
    def __init__(self, findings):
        self.findings = findings
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason="end_turn", parsed_output=FindingsBatch(findings=self.findings))


def fake_client(findings):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(findings)))


@pytest.fixture
def offline(monkeypatch):
    def fake_get(url, params=None, *, as_json=True):
        if url.endswith("/search"):
            assert "OPEN_ACCESS:y" in params["query"]
            return {"resultList": {"result": [EPMC_RESULT, {**EPMC_RESULT, "pmcid": None, "id": "PPR1",
                                                            "source": "PPR", "doi": "", "journalInfo": None}]}}
        if url.endswith("/PMC9999999/fullTextXML"):
            return JATS.encode()
        raise AssertionError(url)
    monkeypatch.setattr(europepmc, "get", fake_get)


def test_build_query_restricts_to_open_access():
    q = europepmc.build_query('semaglutide AND "heart failure"')
    assert q.startswith('(semaglutide AND "heart failure")') and "HAS_FT:y" in q
    with pytest.raises(ValueError):
        europepmc.build_query("  ")


def test_search_parses_hits(offline):
    hits = europepmc.search_open_access("drug x", limit=5)
    assert hits[0].paper.pmcid == "PMC9999999"
    assert hits[0].paper.authors == ["Smith J", "Jones K"]
    assert hits[0].pub_types == "Randomized Controlled Trial"
    assert hits[0].abstract == "Background We randomized 600 patients."
    assert hits[1].journal == "Preprint"


def test_extract_results_end_to_end(offline):
    client = fake_client([finding("0.72", "HR"), finding("0.58", "CI lower"),
                          finding("0.99", "CI upper")])  # last one is not in the quote
    a = agent_mod.ManuscriptAgent(client=client, max_papers=1, log=lambda m: None)
    listing = json.loads(a.search_literature("drug x"))
    assert listing[0]["extractable"] and not listing[1]["extractable"]

    out = a.extract_results("pmc9999999", focus="primary endpoint")
    assert "3 findings" in out and "2 quote-and-number matched" in out
    assert "REVIEW_NUMBER_NOT_IN_QUOTE" in out
    assert "primary endpoint" in client.beta.messages.calls[0]["system"]
    assert a.audit[0]["Status"] == "EXTRACTED_REVIEW_REQUIRED"

    # Budget and duplicate guards.
    assert "Already extracted" in a.extract_results("PMC9999999")
    a.seen["PMC1"] = a.seen["PMC9999999"]
    assert "budget" in a.extract_results("PMC1")
    assert "unknown PMCID" in a.extract_results("PMC404")


def test_identity_mismatch_is_rejected(offline, monkeypatch):
    a = agent_mod.ManuscriptAgent(client=fake_client([]), log=lambda m: None)
    a.search_literature("drug x")
    a.seen["PMC9999999"].paper.doi = "10.1000/some.other.paper"
    out = a.extract_results("PMC9999999")
    assert out.startswith("ERROR") and "IDENTITY REJECTED" in out
    assert a.audit[0]["Status"] == "FULL_TEXT_UNAVAILABLE_OR_REJECTED"


def test_run_and_save(offline, tmp_path):
    client = fake_client([finding("0.72", "HR")])
    seen_tools = {}

    def tool_runner(**kwargs):
        tools = {t.name: t for t in kwargs["tools"]}
        seen_tools.update(tools)
        tools["search_literature"].call({"query": "drug x"})
        tools["extract_results"].call({"pmcid": "PMC9999999", "focus": "primary endpoint"})
        yield SimpleNamespace(stop_reason="end_turn",
                              content=[SimpleNamespace(type="text", text="HR 0.72 (Smith 2024).")])

    client.beta.messages.tool_runner = tool_runner
    a = agent_mod.ManuscriptAgent(client=client, log=lambda m: None)
    answer = a.run("Does drug X help heart failure?")
    assert answer == "HR 0.72 (Smith 2024)."
    assert set(seen_tools) == {"search_literature", "extract_results"}
    paths = a.save(str(tmp_path), "Does drug X help heart failure?", answer)
    assert "0.72" in open(paths["findings"], encoding="utf-8-sig").read()
    assert "PMC9999999" in open(paths["audit"], encoding="utf-8-sig").read()
