"""
ledger.py - Grounding Ledger
============================
The data structure that makes a draft VALIDATABLE.

THE PROBLEM (Day 4, "Why evaluating vibe coding agents is different":
             "the user often cannot validate the output")
  A reader cannot re-derive a 14-paper survey section from scratch to check it,
  just as a developer cannot review 600 lines of generated code line by line.
  The gap between "the agent thinks it succeeded" and "the output is actually
  correct" is the central problem. In code, the artefact is the diff; in a
  survey, the artefact is prose. Either way, ungrounded fluency is the danger.

THE MECHANISM
  The Writer emits prose as a list of CLAIMS. Each claim carries a source: the
  DOI of the paper it is about and the index of the specific Method-Card finding
  it rests on. The ledger binds every sentence to a checkable source span. The
  Verifier then walks the ledger claim-by-claim; unsupported claims are flagged
  red and routed back to the Writer (self-repair). Grounding precision -- the
  fraction of claims the Verifier upholds -- is the headline quality metric.

This is deliberately analogous to the whitepaper's "Vibe Diff": before the human
accepts the output, the system shows exactly how each piece of the output maps
back to a source they can inspect.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    SUPPORTED = "supported"          # claim is entailed by its cited finding
    UNSUPPORTED = "unsupported"      # claim not backed by the cited finding
    OVERREACH = "overreach"          # claim says more than the finding supports
    UNSOURCED = "unsourced"          # claim carries no source at all (auto-fail)
    PENDING = "pending"              # not yet verified


@dataclass
class Claim:
    text: str
    source_doi: str | None      # None => UNSOURCED, an automatic failure
    finding_index: int | None   # which key_finding of that paper supports it
    verdict: Verdict = Verdict.PENDING
    verifier_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


@dataclass
class GroundingLedger:
    section: str
    claims: list[Claim] = field(default_factory=list)

    def add(self, text: str, source_doi: str | None, finding_index: int | None) -> None:
        self.claims.append(Claim(text, source_doi, finding_index))

    # --- metrics -----------------------------------------------------------
    def grounding_precision(self) -> float:
        """Fraction of claims the Verifier upheld as SUPPORTED."""
        if not self.claims:
            return 0.0
        ok = sum(1 for c in self.claims if c.verdict == Verdict.SUPPORTED)
        return ok / len(self.claims)

    def failing_claims(self) -> list[Claim]:
        """Claims that must be rewritten (anything not SUPPORTED and verified)."""
        return [c for c in self.claims
                if c.verdict in (Verdict.UNSUPPORTED, Verdict.OVERREACH, Verdict.UNSOURCED)]

    def render_prose(self) -> str:
        """The human-readable section text (claims joined into paragraphs)."""
        return " ".join(c.text for c in self.claims)

    def render_ledger_view(self) -> str:
        """The audit view: every sentence with its verdict and source.

        This is the on-screen artefact for the demo -- click a sentence, see the
        source it maps to and whether the Verifier upheld it.
        """
        lines = [f"GROUNDING LEDGER - {self.section}",
                 f"grounding precision: {self.grounding_precision():.2f} "
                 f"({sum(1 for c in self.claims if c.verdict==Verdict.SUPPORTED)}"
                 f"/{len(self.claims)} claims supported)", ""]
        marks = {Verdict.SUPPORTED: "[OK]", Verdict.UNSUPPORTED: "[XX]",
                 Verdict.OVERREACH: "[!!]", Verdict.UNSOURCED: "[??]",
                 Verdict.PENDING: "[..]"}
        for i, c in enumerate(self.claims, 1):
            src = c.source_doi or "NO SOURCE"
            fi = f"#f{c.finding_index}" if c.finding_index is not None else ""
            lines.append(f"{marks[c.verdict]} {i:>2}. {c.text}")
            lines.append(f"       source: {src} {fi}"
                         + (f"  ({c.verifier_note})" if c.verifier_note else ""))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"section": self.section,
                "grounding_precision": self.grounding_precision(),
                "claims": [c.to_dict() for c in self.claims]}
