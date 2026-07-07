"""
crossref_client.py
==================
Thin client over the Crossref REST API used by the scholarly-mcp server.

Design decisions (referenced in the whitepaper's "Security by Design" section):

1. Offline-cache-first egress (Day 4, Pillar 1 - "Egress Governance").
   The whitepaper recommends forcing agents to fetch external information
   "exclusively through offline caches or dedicated, pre-sanitised web-crawling
   services." We honour that: every online Crossref response is written to a
   local cache keyed by DOI, and an `--offline` mode serves purely from cache.
   This makes the whole pipeline reproducible with zero network access and
   removes an entire class of egress-based attack surface.

2. Single, pinned egress endpoint.
   The client only ever talks to api.crossref.org. There is no dynamic,
   agent-controlled URL construction, so a poisoned Method Card cannot redirect
   the fetch to an attacker-controlled host (Zero Ambient Authority, Pillar 5).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

CROSSREF_BASE = "https://api.crossref.org/works"
# A polite User-Agent with contact info is the Crossref-recommended etiquette
# and routes you to their faster "polite pool".
USER_AGENT = "SurveyForge/0.1 (https://github.com/you/surveyforge; mailto:you@example.com)"

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def _cache_path(doi: str) -> Path:
    # DOIs contain '/' and other chars illegal in filenames; slugify them.
    slug = re.sub(r"[^a-zA-Z0-9._-]", "_", doi)
    return CACHE_DIR / f"{slug}.json"


def _normalise(message: dict[str, Any]) -> dict[str, Any]:
    """Reduce a raw Crossref 'message' object to the fields the agents need.

    Keeping the normalised shape small is deliberate: the Reader agent should
    receive a dense, high-signal payload rather than the full sprawling Crossref
    record (Day 1, "Context Engineering as a Financial Lever").
    """
    authors = [
        " ".join(filter(None, [a.get("given"), a.get("family")]))
        for a in message.get("author", [])
    ]
    title = (message.get("title") or [""])[0]
    container = (message.get("container-title") or [""])[0]
    issued = message.get("issued", {}).get("date-parts", [[None]])[0]
    year = issued[0] if issued else None
    return {
        "doi": message.get("DOI"),
        "title": title,
        "authors": authors,
        "journal": container,
        "year": year,
        "volume": message.get("volume"),
        "issue": message.get("issue"),
        "page": message.get("page"),
        "url": message.get("URL"),
        "abstract": _strip_jats(message.get("abstract", "")),
        "type": message.get("type"),
    }


def _strip_jats(abstract: str) -> str:
    """Crossref abstracts arrive wrapped in JATS XML tags. Strip them.

    NOTE: this text originates from a third party and is treated as UNTRUSTED
    downstream. Stripping markup here is cosmetic; the actual injection defence
    lives in security/sanitizer.py, which wraps this text in explicit content
    boundaries before it ever reaches the model.
    """
    return re.sub(r"<[^>]+>", "", abstract).strip()


class CrossrefClient:
    def __init__(self, offline: bool = False, timeout: float = 20.0):
        self.offline = offline
        self.timeout = timeout

    def get_metadata(self, doi: str) -> dict[str, Any]:
        """Return normalised metadata for a DOI, cache-first."""
        cache = _cache_path(doi)

        # Offline mode: cache is the only source of truth.
        if self.offline:
            if cache.exists():
                return json.loads(cache.read_text())
            raise RuntimeError(
                f"offline mode: no cached record for {doi}. "
                f"Run once online to populate the cache."
            )

        # Online mode: serve from cache if present, else fetch + persist.
        if cache.exists():
            return json.loads(cache.read_text())

        resp = httpx.get(
            f"{CROSSREF_BASE}/{doi}",
            headers={"User-Agent": USER_AGENT},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        normalised = _normalise(resp.json()["message"])
        cache.write_text(json.dumps(normalised, indent=2, ensure_ascii=False))
        return normalised

    def search(self, query: str, rows: int = 5) -> list[dict[str, Any]]:
        """Search Crossref by free-text query. Online only."""
        if self.offline:
            raise RuntimeError("offline mode does not support open-ended search.")
        resp = httpx.get(
            CROSSREF_BASE,
            headers={"User-Agent": USER_AGENT},
            params={"query": query, "rows": rows},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return [_normalise(m) for m in resp.json()["message"]["items"]]
