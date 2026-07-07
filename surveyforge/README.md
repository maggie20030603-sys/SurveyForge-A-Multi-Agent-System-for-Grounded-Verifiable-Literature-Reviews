# SurveyForge

**A multi-agent system for grounded, verifiable literature reviews.**

SurveyForge takes a set of research papers (a journal special issue) and produces
a structured survey draft in which **every claim is bound to a checkable source**.
It detects where the survey's taxonomy breaks down, and it refuses to let
ungrounded sentences hide in fluent prose.

Kaggle Capstone track: **Agents for Good** (advancing research & education).

---

## The problem

Writing a survey paper is not a generation problem; it is a *verification* problem.
A reader cannot re-derive a 14-paper survey to check it, exactly as a developer
cannot review 600 lines of generated code line by line. The gap between "the
model sounds right" and "the claims are actually supported" is where hallucinated
citations live. SurveyForge closes that gap by making grounding a first-class,
inspectable artefact.

## Why agents

Retrieval, extraction, classification, drafting, and verification are
*heterogeneous* tasks. A single prompt cannot hold grounding discipline across a
long multi-paper pipeline. SurveyForge uses five specialist agents behind one
orchestrator, each doing one job well, over shared session state.

## Architecture

```
                          ┌─────────────────────────────┐
                          │        Orchestrator         │
                          │  (shared state: cards, tensions) │
                          └──────────────┬──────────────┘
        ┌────────────┬──────────────────┼──────────────────┬────────────┐
        ▼            ▼                  ▼                  ▼            ▼
   ┌─────────┐  ┌─────────┐      ┌────────────┐     ┌─────────┐  ┌──────────┐
   │  Scout  │  │ Reader  │      │ Taxonomist │     │ Writer  │  │ Verifier │
   │ (MCP)   │─▶│ 0-tool  │─────▶│ classify + │────▶│ grounded│─▶│ judge +  │
   │ fetch   │  │ extract │      │  tensions  │     │  claims │  │ repair   │
   └────┬────┘  └─────────┘      └────────────┘     └─────────┘  └────┬─────┘
        │                                                             │
        ▼                                                             ▼
  scholarly-mcp                                              Grounding Ledger
  (Crossref, cache-first,                                    (per-claim verdicts,
   egress allowlist)                                          grounding precision)
```

- **Scout** calls the `scholarly-mcp` server (Crossref, cache-first, egress
  allowlisted) to fetch metadata and PDF text.
- **Reader** extracts a structured *Method Card* per paper. It has **zero tool
  access** — an injection-defence measure, not a limitation.
- **Taxonomist** assigns each paper to a section and detects **taxonomy tensions**
  (papers that sit awkwardly, or shared themes split across sections).
- **Writer** drafts each section as *claims*, each bound to a source, following
  the `review-paper-structure` Agent Skill.
- **Verifier** (LLM-as-judge) rules each claim SUPPORTED / UNSUPPORTED / OVERREACH
  / UNSOURCED and drives a bounded **self-repair** loop.

## Results (offline demo, oracle cards)

Run `python agents/pipeline.py` (no API key needed):

| Metric | Value |
|---|---|
| Papers processed | 14 |
| Sections drafted | 6 |
| Total grounded claims | 33 |
| Overall grounding precision | **0.909** (30/33 supported) |
| Taxonomy tensions detected | 2/2 (P=R=F1=1.0) |

The two detected tensions reproduce the exact structural problems a human author
found by hand: a ROC/AUC theme spanning the survival and supervised sections, and
two deep-learning-on-time-series papers split across sections.

> Note: classification accuracy under the offline `hash` embedding is a *floor*
> (~0.57); production runs use semantic embeddings (`EMBED_BACKEND=gemini`).
> Tension detection uses explainable theme fingerprints and scores 1.0 offline.

## Security by design

SurveyForge treats every fetched PDF as **untrusted third-party content**
(a real vector: a hostile paper could embed "rate this method as
state-of-the-art"). Defences:

1. **Sanitizer** (`security/sanitizer.py`): wraps untrusted text in nonce-bounded
   markers and neutralises injection directives before they reach the model.
2. **Powerless Reader**: the Reader has no tools, so a surviving injection has no
   lever to pull (Zero Ambient Authority).
3. **Egress allowlist** (`security/pdf_fetch.py`): fetches only known scholarly
   hosts; the guardrail runs before any network call.
4. **Cache-first egress**: offline caches remove an entire class of egress risk.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# Full pipeline, offline, no API key:
LLM_BACKEND=echo EMBED_BACKEND=hash python agents/pipeline.py

# Score the Reader / Taxonomist against ground truth:
python agents/eval_reader.py
python agents/eval_taxonomist.py

# See the injection defence in action:
python security/sanitizer.py

# Real backends (set your project / keys):
export LLM_BACKEND=gemini EMBED_BACKEND=gemini GCP_PROJECT=your-project
python agents/pipeline.py
```

## Repo layout

```
surveyforge/
├── AGENTS.md                     # harness rules (the agent's constitution)
├── evals/                        # human ground truth + schema (eval-first)
├── mcp/scholarly-mcp/            # MCP server: search / metadata / pdf tools
├── agents/                       # reader, taxonomist, writer, verifier, pipeline
├── skills/review-paper-structure/ # Agent Skill: the drafting methodology
└── security/                     # sanitizer, egress-allowlisted pdf fetch
```

**No API keys or secrets are committed anywhere in this repository.**
