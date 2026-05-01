"""
main.py — Terminal-based support ticket triage agent.

Usage:
    python code/main.py

Reads:  support_tickets/support_tickets.csv
Writes: support_tickets/output.csv  (one row written per ticket, crash-safe)

Requires GROQ_API_KEY environment variable (set in .env or .env.example).
Get a free key at: https://console.groq.com/keys
"""

import csv
import os
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from groq import Groq

# Allow running from repo root or from code/ directory
_HERE = Path(__file__).parent
_REPO_ROOT = _HERE.parent
sys.path.insert(0, str(_HERE))

load_dotenv(_REPO_ROOT / ".env", override=False)
load_dotenv(_REPO_ROOT / ".env.example", override=False)  # fallback

from corpus import load_corpus
from retriever import build_indexes, retrieve
from escalation import check_escalation, escalation_response
from agent import call_agent
from output_schema import TicketOutput, IncrementalCSVWriter

TICKETS_CSV = _REPO_ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_CSV = _REPO_ROOT / "support_tickets" / "output.csv"
DATA_DIR = str(_REPO_ROOT / "data")

OOS_THRESHOLD = 1.0

COMPANY_ALIASES = {
    "hackerrank": "hackerrank",
    "claude": "claude",
    "visa": "visa",
    "none": None,
    "": None,
}


def _normalise_company(raw: str) -> Optional[str]:
    return COMPANY_ALIASES.get(raw.strip().lower(), None)


def _infer_company_from_text(text: str) -> Optional[str]:
    lower = text.lower()
    if "hackerrank" in lower:
        return "hackerrank"
    if "claude" in lower or "anthropic" in lower:
        return "claude"
    if "visa" in lower:
        return "visa"
    return None


def _read_tickets(path: Path):
    tickets = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tickets.append({
                "issue": row.get("Issue", "").strip(),
                "subject": row.get("Subject", "").strip(),
                "company_raw": row.get("Company", "").strip(),
            })
    return tickets


# Rules whose product_area is unambiguous regardless of ticket content.
_RULE_PRODUCT_AREA: dict = {
    "platform_outage":    {"hackerrank": "general_help", "claude": "troubleshooting", "visa": "general_support"},
    "identity_theft":     {"visa": "fraud", "hackerrank": "general_help", "claude": "account_management"},
    "financial_distress": {"visa": "consumer_support", "hackerrank": "general_help", "claude": "billing"},
}

# Keyword patterns applied when the rule alone doesn't determine the area.
# Each entry: (compiled regex, product_area). First match wins.
import re as _re
_KEYWORD_AREA: dict = {
    "hackerrank": [
        (_re.compile(r"team|seat|remove\s+(user|employee|interviewer|member|them)|has\s+left|left\s+the\s+(company|team)|permission", _re.I), "settings"),
        (_re.compile(r"score|assessment|graded|test\s+result|certificate", _re.I), "screen"),
        (_re.compile(r"billing|payment|subscription|invoice", _re.I), "general_help"),
        (_re.compile(r"integration|ats|sso|scim|api|webhook", _re.I), "integrations"),
        (_re.compile(r"interview", _re.I), "interviews"),
    ],
    "claude": [
        (_re.compile(r"workspace|team\s+plan|seat|admin|enterprise|organisation|org\b", _re.I), "team_and_enterprise"),
        (_re.compile(r"\bapi\b|rate.limit|console|api.key", _re.I), "claude_api_and_console"),
        (_re.compile(r"billing|subscription|payment|invoice|plan", _re.I), "billing"),
        (_re.compile(r"data|privacy|gdpr|crawl|personal", _re.I), "privacy_and_legal"),
        (_re.compile(r"outage|down|failing|broken|not.working", _re.I), "troubleshooting"),
    ],
    "visa": [
        (_re.compile(r"refund|dispute|wrong.product|merchant\s+sent|chargeback|unauthoris", _re.I), "dispute_resolution"),
        (_re.compile(r"fraud|stolen|compromised|suspicious", _re.I), "fraud"),
        (_re.compile(r"travel|abroad|emergency|blocked.*travel|international.trip", _re.I), "travel_support"),
        (_re.compile(r"minimum.spend|checkout.fee|exchange.rate|traveller", _re.I), "consumer_support"),
    ],
}


def _fallback_product_area(company: Optional[str], rule_name: str = "") -> str:
    if rule_name and rule_name in _RULE_PRODUCT_AREA:
        mapping = _RULE_PRODUCT_AREA[rule_name]
        if company and company in mapping:
            return mapping[company]
    if company == "hackerrank":
        return "general_help"
    if company == "claude":
        return "account_management"
    if company == "visa":
        return "general_support"
    return "general_support"


def _infer_product_area(query: str, company: Optional[str], rule_name: str) -> str:
    """
    Infer product_area for a rule-escalated ticket without calling the LLM.

    Priority:
    1. Hard-coded rule→area table (platform_outage, identity_theft, financial_distress).
    2. Keyword scan of the ticket text — handles impossible_demand tickets like
       workspace access (→ team_and_enterprise) or Visa disputes (→ dispute_resolution)
       which the static table can't distinguish.
    3. Generic company fallback.
    """
    if rule_name in _RULE_PRODUCT_AREA:
        mapping = _RULE_PRODUCT_AREA[rule_name]
        if company and company in mapping:
            return mapping[company]

    if company and company in _KEYWORD_AREA:
        for pattern, area in _KEYWORD_AREA[company]:
            if pattern.search(query):
                return area

    return _fallback_product_area(company, rule_name)


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY not set.")
        print("Get a free key at https://console.groq.com/keys")
        print("Then add it to .env.example: GROQ_API_KEY=gsk_...")
        sys.exit(1)

    print("=== Support Ticket Triage Agent ===\n", flush=True)

    print("Loading corpus...", end=" ", flush=True)
    docs = load_corpus(DATA_DIR)
    print(f"{len(docs)} documents loaded.", flush=True)

    print("Building BM25 indexes...", end=" ", flush=True)
    indexes, index_map = build_indexes(docs)
    print("done.\n", flush=True)

    tickets = _read_tickets(TICKETS_CSV)
    total = len(tickets)
    print(f"Processing {total} tickets from: {TICKETS_CSV}\n", flush=True)
    print("-" * 60, flush=True)

    client = Groq(api_key=api_key)
    csv_writer = IncrementalCSVWriter(str(OUTPUT_CSV))
    api_call_count = 0

    try:
        for idx, ticket in enumerate(tickets, 1):
            issue = ticket["issue"]
            subject = ticket["subject"]
            company_raw = ticket["company_raw"]

            company = _normalise_company(company_raw)
            if company is None:
                company = _infer_company_from_text(f"{subject} {issue}")

            query = f"{subject} {issue}".strip()

            try:
                # Pre-LLM escalation check
                should_esc, rule_name, reason, req_type = check_escalation(issue, subject, company)

                if should_esc:
                    output = TicketOutput(
                        issue=issue,
                        subject=subject,
                        company=company_raw,
                        response=escalation_response(),
                        product_area=_infer_product_area(query, company, rule_name),
                        status="escalated",
                        request_type=req_type,
                        justification=reason,
                    )
                    print(f"Ticket {idx}/{total}: [{subject or '(no subject)'}] -> ESCALATED (rule: {rule_name})", flush=True)

                else:
                    retrieved_docs, best_score = retrieve(
                        query=query,
                        company=company,
                        docs=docs,
                        indexes=indexes,
                        index_map=index_map,
                        top_k=5,
                    )

                    result = call_agent(
                        ticket={**ticket, "company": company_raw},
                        docs=retrieved_docs,
                        client=client,
                        best_score=best_score,
                        oos_threshold=OOS_THRESHOLD,
                        call_index=api_call_count,
                    )
                    api_call_count += 1

                    status_label = result.get("status", "escalated").upper()
                    output = TicketOutput(
                        issue=issue,
                        subject=subject,
                        company=company_raw,
                        response=result.get("response", ""),
                        product_area=result.get("product_area", "general_support"),
                        status=result.get("status", "escalated"),
                        request_type=result.get("request_type", "product_issue"),
                        justification=result.get("justification", ""),
                    )
                    print(
                        f"Ticket {idx}/{total}: [{subject or '(no subject)'}] "
                        f"-> {status_label}  (score={best_score:.2f})",
                        flush=True,
                    )

                csv_writer.write_row(output)  # written to disk immediately

            except Exception as e:
                # Don't let one bad ticket kill the whole run — escalate it
                print(f"Ticket {idx}/{total}: ERROR — {e}", flush=True)
                fallback = TicketOutput(
                    issue=issue,
                    subject=subject,
                    company=company_raw,
                    response=escalation_response(),
                    product_area=_fallback_product_area(company),
                    status="escalated",
                    request_type="product_issue",
                    justification=f"Processing error: {str(e)[:120]}",
                )
                csv_writer.write_row(fallback)

    finally:
        csv_writer.close()

    print("-" * 60, flush=True)


if __name__ == "__main__":
    main()
