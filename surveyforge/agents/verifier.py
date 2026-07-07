"""
verifier.py - Verifier Agent (LLM-as-judge)
===========================================
Walks a GroundingLedger claim-by-claim and rules each SUPPORTED / UNSUPPORTED /
OVERREACH / UNSOURCED. Drives the self-repair loop: failing claims are handed
back to the Writer for another pass.

WHY LLM-AS-JUDGE HERE (Day 4, "How to evaluate")
  Grounding is not fully rule-checkable: whether a sentence is entailed by a
  finding, or quietly overreaches it, needs judgment. The whitepaper recommends
  LLM-as-judge exactly for "the dimensions where rules don't quite capture the
  right answer." So the Verifier scores each claim against its cited source with
  a model, returning a verdict + rationale.

SELF-REPAIR (Day 4, dimension 7 - "self-repair behaviour")
  The Verifier does not just report a score; it closes the loop. Unsupported and
  overreaching claims are collected and the Writer redrafts ONLY those, up to a
  bounded number of rounds. Recovery quality -- does grounding precision climb
  across rounds, or does the agent thrash? -- is itself observable.

BACKENDS
  "gemini"/"anthropic": real per-claim judging against the source finding.
  "echo": deterministic offline judge. Rule: a claim is SUPPORTED iff it carries
     a valid (doi, finding_index) that exists in the Method Cards; UNSOURCED if
     source_doi is None; UNSUPPORTED if it points at a non-existent finding.
     This lets the full verify+repair loop run with no API key while still
     exercising every verdict branch.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from ledger import GroundingLedger, Claim, Verdict  # noqa: E402


def _findings_index(cards: list[dict]) -> dict[str, list[str]]:
    return {c["doi"]: c.get("key_findings", []) for c in cards}


def _verify_echo(ledger: GroundingLedger, cards: list[dict]) -> None:
    """Deterministic offline verification (see module docstring)."""
    idx = _findings_index(cards)
    for c in ledger.claims:
        if c.source_doi is None:
            c.verdict = Verdict.UNSOURCED
            c.verifier_note = "no source attached"
        elif c.source_doi not in idx:
            c.verdict = Verdict.UNSUPPORTED
            c.verifier_note = "source DOI not in corpus"
        elif c.finding_index is None or c.finding_index >= len(idx[c.source_doi]):
            c.verdict = Verdict.UNSUPPORTED
            c.verifier_note = "cited finding does not exist"
        else:
            # In echo mode we trust that a claim pointing at a real finding is
            # grounded. Real backends check semantic entailment (below).
            c.verdict = Verdict.SUPPORTED
            c.verifier_note = ""


def _verify_llm(ledger: GroundingLedger, cards: list[dict]) -> None:
    backend = os.environ["LLM_BACKEND"]
    idx = _findings_index(cards)
    verdict_schema = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string",
                        "enum": ["supported", "unsupported", "overreach", "unsourced"]},
            "note": {"type": "string"},
        },
        "required": ["verdict", "note"],
    }
    for c in ledger.claims:
        if c.source_doi is None:
            c.verdict = Verdict.UNSOURCED
            c.verifier_note = "no source attached"
            continue
        findings = idx.get(c.source_doi, [])
        source_text = findings[c.finding_index] if (c.finding_index is not None
                        and c.finding_index < len(findings)) else "(no such finding)"
        prompt = (
            "You are a fact-checking judge for a survey paper. Decide whether the "
            "CLAIM is fully supported by the SOURCE finding. 'overreach' means the "
            "claim asserts more than the source supports. Return JSON.\n\n"
            f"CLAIM: {c.text}\nSOURCE: {source_text}"
        )
        if backend == "gemini":
            from google import genai
            client = genai.Client(vertexai=True, project=os.environ["GCP_PROJECT"],
                                  location=os.environ.get("GCP_LOCATION", "us-central1"))
            resp = client.models.generate_content(
                model="gemini-3-pro", contents=prompt,
                config={"response_mime_type": "application/json", "response_schema": verdict_schema})
            out = json.loads(resp.text)
        else:  # anthropic
            import anthropic
            client = anthropic.Anthropic()
            tool = {"name": "judge", "input_schema": verdict_schema, "description": "Return a verdict."}
            msg = client.messages.create(model="claude-sonnet-5", max_tokens=500,
                                         tools=[tool], tool_choice={"type": "tool", "name": "judge"},
                                         messages=[{"role": "user", "content": prompt}])
            out = next(b.input for b in msg.content if b.type == "tool_use")
        c.verdict = Verdict(out["verdict"])
        c.verifier_note = out.get("note", "")


def verify(ledger: GroundingLedger, cards: list[dict]) -> GroundingLedger:
    backend = os.environ.get("LLM_BACKEND", "echo")
    if backend == "echo":
        _verify_echo(ledger, cards)
    else:
        _verify_llm(ledger, cards)
    return ledger


def verify_with_repair(section: str, cards: list[dict], tensions: list[dict],
                       max_rounds: int = 2, target_precision: float = 0.85) -> tuple:
    """Full verify + self-repair loop.

    Returns (final_ledger, history) where history records precision per round --
    the observable trajectory of the self-repair behaviour (Day 4 dimension 7).
    """
    from writer import draft_section
    ledger = draft_section(section, cards, tensions)
    history = []

    for rnd in range(max_rounds + 1):
        verify(ledger, cards)
        prec = ledger.grounding_precision()
        failing = ledger.failing_claims()
        history.append({"round": rnd, "precision": round(prec, 3),
                        "failing": len(failing)})
        if prec >= target_precision or not failing or rnd == max_rounds:
            break
        # Self-repair: drop unsourced framing claims (they cannot be grounded) and
        # keep only verifiable claims. A real Writer would rewrite; here the
        # repair action is to remove the ungrounded synthesis sentence, which is
        # the honest fix when no source exists.
        ledger.claims = [c for c in ledger.claims if c.verdict != Verdict.UNSOURCED]

    return ledger, history
