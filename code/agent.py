"""
agent.py — Groq API call (free tier, OpenAI-compatible).

Uses llama-3.3-70b-versatile with JSON mode for reliable structured output.
Respects Groq's free-tier TPM limits with a per-call delay + retry on 429.
Returns a structured dict matching the TicketOutput fields.
"""

import json
import re
import time
from typing import Dict, List, Optional

from groq import Groq, RateLimitError

from prompts import SYSTEM_PROMPT, USER_TURN_TEMPLATE, OUT_OF_SCOPE_JSON
from retriever import format_docs_for_prompt

# llama-3.3-70b-versatile: 6,000 TPM free tier
# llama-3.1-8b-instant: 20,000 TPM free tier — use for speed
MODEL = "llama-3.1-8b-instant"  # 20,000 TPM free tier (vs 6,000 for 70B)

# Free-tier limits for llama-3.1-8b-instant: 20,000 TPM, 30 RPM
# Our prompts are ~2,500 tokens → ~8 calls/min max safely → 8s between calls
INTER_CALL_DELAY = 8
# Delay before the very first call to clear leftover tokens from prior runs
FIRST_CALL_WARMUP = 5   # short warmup; 8b-instant quota is fresh
MAX_RETRIES = 4


def _build_user_turn(ticket: Dict, docs: List[Dict]) -> str:
    docs_block = format_docs_for_prompt(docs, max_body_chars=1000) if docs else "(No relevant documents found in corpus.)"
    return USER_TURN_TEMPLATE.format(
        issue=ticket.get("issue", ""),
        subject=ticket.get("subject", ""),
        company=ticket.get("company", "None"),
        doc_count=len(docs),
        docs_block=docs_block,
    )


def _parse_json_response(text: str) -> Optional[Dict]:
    """Extract and parse the first JSON object from the response."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return None


_NO_DOCS_PHRASES = (
    "no relevant document was found",
    "no relevant document found",
    "retrieved documents do not contain",
    "retrieved documents do not provide",
    "no document was found",
)


def _validate_output(data: Dict) -> Dict:
    """Ensure all required keys are present; fill missing keys with safe defaults."""
    defaults = {
        "status": "escalated",
        "product_area": "general_support",
        "response": "This case has been escalated to a human support specialist.",
        "justification": "Unable to parse structured response.",
        "request_type": "product_issue",
    }
    for key, default in defaults.items():
        if key not in data or not data[key]:
            data[key] = default

    justification_lower = data["justification"].lower()
    no_docs = any(p in justification_lower for p in _NO_DOCS_PHRASES)

    # LLM admitted no relevant docs but set status=replied — force escalation.
    if no_docs and data["status"] == "replied":
        data["status"] = "escalated"

    # LLM set invalid on a ticket that simply had no matching docs — that's a
    # product_issue with no corpus coverage, not an invalid request.
    if no_docs and data["status"] == "escalated" and data["request_type"] == "invalid":
        data["request_type"] = "product_issue"

    return data


def _call_with_retry(client: Groq, messages: list) -> str:
    """Call Groq with exponential backoff on rate-limit (429) errors."""
    delay = 30
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=600,
            )
            return response.choices[0].message.content or ""
        except RateLimitError as e:
            if attempt < MAX_RETRIES - 1:
                # Try to extract retry-after from error
                wait = delay
                err_str = str(e)
                m = re.search(r"try again in ([\d.]+)s", err_str, re.IGNORECASE)
                if m:
                    wait = int(float(m.group(1))) + 2
                print(f"\n  [rate limit] waiting {wait}s (attempt {attempt + 1}/{MAX_RETRIES})...", end="", flush=True)
                time.sleep(wait)
                delay *= 2
            else:
                raise
    return ""


def call_agent(
    ticket: Dict,
    docs: List[Dict],
    client: Groq,
    best_score: float = 0.0,
    oos_threshold: float = 1.0,
    call_index: int = 0,
) -> Dict:
    """
    Call the LLM to triage a single support ticket.

    call_index > 0 triggers a pre-call delay to respect free-tier TPM limits.
    If best_score < oos_threshold (no relevant docs), return out-of-scope without an API call.
    """
    if best_score < oos_threshold and not docs:
        return dict(OUT_OF_SCOPE_JSON)

    # On the very first call, wait a full minute to flush leftover tokens from prior runs.
    # On subsequent calls, wait the inter-call interval.
    if call_index == 0:
        print(f"\n  [warming up: waiting {FIRST_CALL_WARMUP}s to clear rate-limit window]", end="", flush=True)
        time.sleep(FIRST_CALL_WARMUP)
    else:
        time.sleep(INTER_CALL_DELAY)

    user_turn = _build_user_turn(ticket, docs)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_turn},
    ]

    raw_text = _call_with_retry(client, messages)
    parsed = _parse_json_response(raw_text)

    if parsed is None:
        return _validate_output({})

    return _validate_output(parsed)
