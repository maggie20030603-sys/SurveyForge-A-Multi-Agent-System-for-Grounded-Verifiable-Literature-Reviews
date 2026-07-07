"""
eval_reader.py
==============
Scores Reader-agent Method Card extraction against the human ground truth in
evals/ground_truth.json. This is the "eval-first" discipline from both
whitepapers: the scorer exists before the extraction is trusted, and every run
is measured, not eyeballed.

Metrics per paper:
  - feature P/R/F1 : complex_data_features vs ground truth (set-based)
  - method recall  : fraction of ground-truth methods matched (fuzzy substring)

Usage:
  python agents/eval_reader.py            # uses whatever LLM_BACKEND is set
  LLM_BACKEND=echo python agents/eval_reader.py   # wiring smoke-test (0 scores)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "agents"))
from reader import MethodCard  # noqa: E402


def _prf(pred: set, gold: set) -> tuple[float, float, float]:
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def _method_recall(pred: list[str], gold: list[str]) -> float:
    """Fuzzy: a gold method counts as matched if any predicted string shares a
    significant token span with it (case-insensitive substring either way)."""
    if not gold:
        return 1.0
    pred_l = [m.lower() for m in pred]
    matched = 0
    for g in gold:
        gl = g.lower()
        if any(gl in p or p in gl or _token_overlap(gl, p) for p in pred_l):
            matched += 1
    return matched / len(gold)


def _token_overlap(a: str, b: str, thresh: float = 0.5) -> bool:
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return False
    return len(ta & tb) / min(len(ta), len(tb)) >= thresh


def score(cards: dict[str, MethodCard], gt_path: Path) -> dict:
    gt = json.loads(gt_path.read_text())
    rows = []
    for paper in gt["papers"]:
        doi = paper["doi"]
        card = cards.get(doi)
        if card is None:
            rows.append({"doi": doi, "status": "MISSING"})
            continue
        fp, fr, ff = _prf(set(card.complex_data_features), set(paper["complex_data_features"]))
        mr = _method_recall(card.methods, paper["methods"])
        rows.append({
            "doi": doi, "id": paper["id"], "status": "OK",
            "feature_f1": round(ff, 3), "feature_p": round(fp, 3), "feature_r": round(fr, 3),
            "method_recall": round(mr, 3),
        })
    ok = [r for r in rows if r["status"] == "OK"]
    summary = {
        "papers_scored": len(ok),
        "mean_feature_f1": round(sum(r["feature_f1"] for r in ok) / len(ok), 3) if ok else 0,
        "mean_method_recall": round(sum(r["method_recall"] for r in ok) / len(ok), 3) if ok else 0,
    }
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    # Smoke test: build empty (echo) cards for all 14 DOIs and score them.
    # With the echo backend every card is empty, so scores are ~0 EXCEPT where
    # ground truth is also empty (paper #14 has no features) -> proves the
    # scorer's edge cases work end to end without any API key.
    gt_path = ROOT / "evals" / "ground_truth.json"
    gt = json.loads(gt_path.read_text())
    cards = {p["doi"]: MethodCard(doi=p["doi"]) for p in gt["papers"]}
    result = score(cards, gt_path)
    print(json.dumps(result["summary"], indent=2))
    print("\nPer-paper (echo backend -> empty cards):")
    for r in result["rows"]:
        if r["status"] == "OK":
            print(f"  #{r['id']:>2} feat_f1={r['feature_f1']} method_r={r['method_recall']}")
