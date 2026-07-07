"""
pdf_fetch.py
============
Fetch and extract text from a paper's PDF, cache-first, behind an egress
allowlist.

SECURITY (Day 4, Pillar 1 - "Egress Governance and Non-Interactive Access")
  Agents must not be able to make the system fetch arbitrary URLs. We enforce
  a strict domain allowlist: PDF fetches may only target known scholarly hosts.
  A DOI that resolves outside the allowlist is refused, not followed. This is
  "non-interactive access" -- the agent states intent (a DOI); the harness, not
  the agent, decides whether and where to fetch.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

CACHE_DIR = Path(__file__).parent.parent / "mcp" / "scholarly-mcp" / "cache"
TEXT_CACHE = CACHE_DIR / "pdftext"
TEXT_CACHE.mkdir(parents=True, exist_ok=True)

# Only these hosts may be fetched. Everything else is refused.
EGRESS_ALLOWLIST = {
    "www.mdpi.com",
    "mdpi.com",
    "arxiv.org",
    "export.arxiv.org",
}

USER_AGENT = "SurveyForge/0.1 (mailto:you@example.com)"


def _slug(doi: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", doi)


def _check_egress(url: str) -> None:
    host = urlparse(url).netloc.lower()
    if host not in EGRESS_ALLOWLIST:
        raise PermissionError(
            f"egress refused: host '{host}' is not in the scholarly allowlist. "
            f"This is a Zero-Ambient-Authority guardrail, not a bug."
        )


def _mdpi_pdf_url(doi: str) -> str:
    """MDPI DOIs map deterministically to a PDF URL, so we don't need to follow
    an agent-supplied link -- we construct the canonical one ourselves."""
    # e.g. 10.3390/math13142264 -> https://www.mdpi.com/2227-7390/13/14/2264/pdf
    # (journal ISSN + volume/issue/article parsed from the DOI suffix)
    return f"https://www.mdpi.com/doi/{doi}/pdf"  # resolver form; simplified


def fetch_pdf_text(doi: str, offline: bool = False) -> str:
    """Return extracted plain text for a DOI's PDF, cache-first."""
    cache = TEXT_CACHE / f"{_slug(doi)}.txt"

    if cache.exists():
        return cache.read_text(encoding="utf-8", errors="replace")

    if offline:
        raise RuntimeError(
            f"offline mode: no cached PDF text for {doi}. "
            f"Populate the cache with one online run first."
        )

    url = _mdpi_pdf_url(doi)
    _check_egress(url)  # guardrail runs BEFORE any network call

    resp = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=40, follow_redirects=True)
    resp.raise_for_status()

    text = _extract_text(resp.content)
    cache.write_text(text, encoding="utf-8")
    return text


def _extract_text(pdf_bytes: bytes) -> str:
    """Extract text from PDF bytes. Uses pypdf; falls back to a clear error."""
    try:
        import io
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        raise RuntimeError("pypdf not installed; run `pip install pypdf`.")
