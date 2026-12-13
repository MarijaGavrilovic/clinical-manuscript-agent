# clinical-manuscript-agent

Find clinical manuscripts online and extract their reported results, with a verbatim
evidence quote and an automatic check behind every number.

## Two ways to use it

| | `agent.py` (new) | `app.py` / `app_2.py` |
|---|---|---|
| What you give it | A research question in plain language | Author and/or topic, then you pick papers |
| Who decides what to search and read | Claude plans the searches, screens abstracts, picks papers | You |
| Sources | Europe PMC open-access full texts (PMC articles and medRxiv/bioRxiv preprints with full text) | PubMed, Crossref, PMC, uploaded PDFs |
| Model | Claude (`claude-opus-5-5` by default) | OpenAI |
| Output | Written answer plus `findings.csv`, `publication_audit.csv`, `summary.md` | Tables and CSV downloads in Streamlit |

## Running the agent

```bash
pip install -r requirements.txt
ant auth login            # or: export ANTHROPIC_API_KEY=...
python agent.py "What were the primary outcome results of randomized trials of SGLT2 inhibitors in heart failure with preserved ejection fraction?" \
    --max-papers 3 --out-dir results
```

Options: `--max-papers` caps how many full texts are extracted (the main cost driver),
`--model` sets the model that plans and answers, and `--extraction-model` sets the one that reads papers.

### How it works

1. **search_literature** tool queries Europe PMC, limited to papers with open-access full text.
   Claude can use Europe PMC syntax such as `PUB_TYPE:"Randomized Controlled Trial"` or `PUB_YEAR:[2020 TO 2026]`.
2. Claude screens the hits on title, publication type and abstract.
3. **extract_results** tool downloads the JATS full text, rejects it unless its DOI and title match the
   search record (`document_parser.parse_jats_xml`), splits it into labelled chunks, asks Claude for every
   numerical result as structured output (`claude_extraction.py`), and runs the deterministic checks in
   `validation.py` (quote is verbatim in the source, number is in the quote, mean/median conflicts).
4. Claude writes the answer using only numbers the tool returned. Everything extracted is saved to CSV.

Findings are machine-extracted candidates. A `QUOTE_AND_NUMBER_MATCHED_REVIEW_CONTEXT` status means the
quote and number were found in the paper, not that the subgroup or table column is right.

## Tests

```bash
python -m pytest -q
```

The agent tests run offline with fake network and model responses.
