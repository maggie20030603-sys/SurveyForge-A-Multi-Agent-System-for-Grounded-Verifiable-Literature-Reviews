"""
eval_taxonomist.py
==================
Scores the Taxonomist against ground truth on two axes:
  1. Classification accuracy : predicted section vs ground-truth section.
  2. Tension detection P/R/F1 : detected tensions vs the four ground-truth
     taxonomy_tension records.

To evaluate the Taxonomist in isolation (decoupled from Reader-extraction noise)
we build "oracle Method Cards" straight from the ground truth -- i.e. we feed the
Taxonomist perfect cards and measure ONLY its classification + tension logic.
End-to-end scoring (Reader + Taxonomist together) comes later in the pipeline
harness.

Usage:
  python agents/eval_taxonomist.py
  EMBED_BACKEND=gemini python agents/eval_taxonomist.py   # real embeddings
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "agents"))
from taxonomist import classify, detect_tensions  # noqa: E402


def oracle_cards(gt: dict) -> list[dict]:
    """Build perfect Method Cards from ground truth (Taxonomist-only eval)."""
    cards = []
    for p in gt["papers"]:
        cards.append({
            "doi": p["doi"],
            "problem_setting": p["title"],
            "methods": p["methods"],
            "statistical_principles": p.get("statistical_principles", []),
            "application_domain": p.get("application_domain", ""),
            "complex_data_features": p["complex_data_features"],
        })
    return cards


def score_classification(classifications, gt) -> dict:
    gold = {p["doi"]: p["section"] for p in gt["papers"]}
    correct = sum(1 for c in classifications if c.section == gold[c.doi])
    rows = [{"doi": c.doi, "pred": c.section, "gold": gold[c.doi],
             "ok": c.section == gold[c.doi], "via": c.method}
            for c in classifications]
    return {"accuracy": round(correct / len(classifications), 3),
            "correct": correct, "total": len(classifications), "rows": rows}


def score_tensions(detected, gt) -> dict:
    """Match detected tensions against ground-truth taxonomy_tension records.

    Ground truth encodes tensions as per-paper records with related_paper_ids.
    We canonicalise both sides to unordered sets of DOIs + type, then do set P/R.
    """
    id_to_doi = {p["id"]: p["doi"] for p in gt["papers"]}

    gold = set()
    for p in gt["papers"]:
        t = p.get("taxonomy_tension")
        if not t:
            continue
        involved = frozenset([p["doi"]] + [id_to_doi[i] for i in t.get("related_paper_ids", [])])
        gold.add((t["type"], involved))

    pred = set()
    for t in detected:
        pred.add((t.type, frozenset(t.paper_ids)))

    tp = len(pred & gold)
    p_ = tp / len(pred) if pred else 0.0
    r_ = tp / len(gold) if gold else 0.0
    f1 = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0
    return {"precision": round(p_, 3), "recall": round(r_, 3), "f1": round(f1, 3),
            "detected": len(pred), "gold": len(gold),
            "matched": sorted([f"{t}:{sorted(s)}" for t, s in (pred & gold)])}


def gold_classifications(gt):
    """Classifications that exactly match ground-truth sections. Used to test the
    tension logic IN ISOLATION from classification errors -- tension detection
    depends on section labels, so we must measure it against correct labels to
    know whether the tension logic itself is sound."""
    from taxonomist import Classification
    return [Classification(p["doi"], p["section"], "gold") for p in gt["papers"]]


if __name__ == "__main__":
    import os
    gt = json.loads((ROOT / "evals" / "ground_truth.json").read_text())
    cards = oracle_cards(gt)

    classifications = classify(cards)
    clf = score_classification(classifications, gt)

    # Tension detection is evaluated on GOLD section labels by default, so its
    # score reflects the tension logic itself rather than upstream classifier
    # noise. Set TENSION_ON_PRED=1 to see end-to-end behaviour instead.
    if os.environ.get("TENSION_ON_PRED"):
        tensions = detect_tensions(cards, classifications)
    else:
        tensions = detect_tensions(cards, gold_classifications(gt))
    ten = score_tensions(tensions, gt)

    print("=== Classification ===")
    print(f"accuracy: {clf['accuracy']} ({clf['correct']}/{clf['total']})")
    for r in clf["rows"]:
        mark = "OK " if r["ok"] else "XX "
        print(f"  {mark}{r['doi']:<22} pred={r['pred'][:28]:<28} via={r['via']}")
    print("\n=== Tension detection ===")
    print(f"P={ten['precision']} R={ten['recall']} F1={ten['f1']} "
          f"(detected {ten['detected']}, gold {ten['gold']})")
    print("matched tensions:")
    for m in ten["matched"]:
        print(f"  {m}")
