"""Candidate extraction with Claude. Same contract as extraction.extract_candidates:
returns a list of models.Finding, which validation.validate_finding then checks."""
from extraction import SYSTEM_PROMPT
from models import FindingsBatch

DEFAULT_MODEL = "claude-opus-5-5"


def extract_candidates_claude(client, chunk: str, model: str = DEFAULT_MODEL, focus: str = ""):
    focus_text = (f"\n\nThe reviewer is most interested in: {focus}. Extract those results "
                  "first and completely; still include other numerical results.") if focus else ""
    response = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT + focus_text,
        messages=[{"role": "user", "content": "ORIGINAL SOURCE TEXT:\n" + chunk}],
        output_format=FindingsBatch,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise ValueError("Model declined this chunk")
    if response.stop_reason == "max_tokens":
        raise ValueError("Output hit max_tokens; chunk has too many findings, use smaller chunks")
    parsed = response.parsed_output
    if parsed is None:
        raise ValueError("Model returned no parsed structured output")
    return parsed.findings
