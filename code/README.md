# Support Ticket Triage Agent

Terminal-based RAG agent for the HackerRank Orchestrate hackathon. Processes 29 support tickets across HackerRank, Claude, and Visa corpora using BM25 retrieval + a title/breadcrumb reranker + Groq LLM for structured reasoning.

## Architecture

```
main.py          — CLI entry point; orchestrates the full pipeline
corpus.py        — Loads all ~770 .md files from data/, parses YAML frontmatter
retriever.py     — BM25Okapi indexes (per-company + global); title/breadcrumb reranker
escalation.py    — Rule-based pre-filter (runs before any LLM call)
agent.py         — Groq API call (llama-3.1-8b-instant); JSON mode; post-processing overrides
prompts.py       — System prompt + user turn template (all text in one place)
output_schema.py — TicketOutput dataclass + IncrementalCSVWriter
requirements.txt — Python dependencies (4 packages)
```

**Pipeline per ticket:**
1. Normalise company field; infer from text if missing
2. Rule-based escalation check (7 rules: harmful code, prompt injection, identity theft, platform outage, score manipulation, impossible demands, financial distress)
3. BM25 retrieval on company-scoped index — top-5 documents
4. Title/breadcrumb reranker — boosts docs whose title matches query tokens (+8 pts/token title, +3 pts/token breadcrumb)
5. Out-of-scope detection — BM25 score < 1.0 → static OOS reply, no API call
6. Groq API call — structured JSON output, temperature=0
7. Post-processing overrides — fix status/request_type contradictions
8. Write row to output.csv immediately (crash-safe)

## Setup

```bash
# 1. Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
.venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r code/requirements.txt

# 3. Set API key
# Option A: copy .env.example to .env and it loads automatically
cp .env.example .env
# Option B: .env.example is read as a fallback — no copy needed if the key is already there

# Get a free Groq key at: https://console.groq.com/keys
# Add to .env or .env.example:  GROQ_API_KEY=gsk_...
```

## Run

```bash
# From repo root:
python code/main.py
```

Output is written to `support_tickets/output.csv`. Each row is flushed to disk immediately — safe to interrupt and resume.

## Design decisions

- **BM25 over vector embeddings**: Support tickets use exact product terminology ("SCIM", "ATS integration", "Workbench") that BM25 matches precisely. No embedding API or model download needed — runs fully offline after `pip install`.
- **Title/breadcrumb reranker**: BM25 scores on body text, so a large document can beat a precisely titled one. The reranker adds a bonus for query tokens in the document title (+8) or breadcrumb path (+3), correcting that bias without replacing BM25.
- **Company-scoped indexes**: Reduces noise dramatically — a HackerRank query never surfaces Visa fraud documents.
- **Pre-LLM escalation rules**: Deterministic regex rules handle clear-cut cases (malicious requests, identity theft, platform outages) before any API call — faster, cheaper, and auditable.
- **Post-processing overrides**: The 8b LLM occasionally contradicts itself (justification says "no relevant document" but status says "replied"). Two Python guards catch and correct this unconditionally.
- **temperature=0**: Fully deterministic output — same tickets always produce the same output.csv.
- **Corpus-only grounding**: System prompt explicitly forbids using training knowledge. Every claim must trace to retrieved documents.
- **Free-tier friendly**: Groq's llama-3.1-8b-instant provides 20,000 TPM free. 8-second inter-call delay keeps all 29 tickets within the limit.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Free Groq API key — get one at https://console.groq.com/keys |
