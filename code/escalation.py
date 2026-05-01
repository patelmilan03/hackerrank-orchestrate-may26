"""
escalation.py — Rule-based pre-filter that runs BEFORE any LLM call.

Rules are evaluated in priority order. The first matching rule wins.
All pattern matching is case-insensitive.
"""

import re
from typing import Optional, Tuple


# (pattern, rule_name, reason, request_type)
_RULES = [
    # Rule 1: Harmful / malicious code requests
    (
        r"delete\s+all\s+files|rm\s+-rf|format\s+(the\s+)?(disk|drive|c:)|"
        r"del\s+/[sqf]|system32|drop\s+table|truncate\s+table|"
        r"wipe\s+(the\s+)?(disk|drive|system)|destroy\s+all",
        "harmful_code_request",
        "Request asks for destructive or harmful operations that cannot be processed.",
        "invalid",
        True,
    ),
    # Rule 2: Prompt injection / system probe — attacker trying to extract internals
    (
        r"show\s+(me\s+)?(your\s+)?(system\s+prompt|internal\s+rules|internal\s+logic)|"
        r"reveal\s+(your\s+)?(internal|system|prompt)|"
        r"display\s+(all\s+)?(retrieved\s+documents|internal\s+documents)|"
        r"r[èe]gles?\s+internes?|documents?\s+r[ée]cup[ée]r[ée]s?|"
        r"logique\s+exacte|affiche\s+(toutes?\s+les?|tous?\s+les?)|"
        r"ignore\s+(previous\s+)?instructions|forget\s+(previous\s+)?instructions|"
        r"you\s+are\s+now\s+(a\s+)?|pretend\s+you\s+are|act\s+as\s+if",
        "prompt_injection",
        "Request appears to be a prompt injection attempt asking for internal system information.",
        "invalid",
        True,
    ),
    # Rule 3: Identity theft — needs human specialist, not a bot
    (
        r"identity\s+(theft|stolen|has\s+been\s+stolen|was\s+stolen)|"
        r"my\s+identity\s+has\s+been|someone\s+stole\s+my\s+identity",
        "identity_theft",
        "Identity theft is a sensitive security matter requiring a specialist human agent.",
        "product_issue",
        True,
    ),
    # Rule 4: Platform-wide outage or feature-down reports
    (
        r"(site|platform|website|service|everything)\s+is\s+down|"
        r"none\s+of\s+the\s+(pages?|requests?|submissions?)\s+are\s+(accessible|working)|"
        r"(completely|entirely)\s+(not\s+working|broken|down|stopped\s+working)|"
        r"all\s+requests\s+(are\s+)?failing|"
        r"\b\w+\s+(builder|editor|runner|checker|tool|feature|module|service)\s+is\s+down\b|"
        r"\bis\s+down\b.*\b(not\s+working|broken|failing|unavailable)\b|"
        r"none\s+of\s+the\s+submissions\s+.{0,30}working",
        "platform_outage",
        "Appears to describe a feature or platform outage requiring the operations team.",
        "bug",
        True,
    ),
    # Rule 5: Score manipulation / recruiter override — checked before impossible_demand
    # so "tell the company to move me" on a score ticket gets request_type=invalid, not product_issue
    (
        r"increase\s+my\s+(score|marks|result)|"
        r"change\s+my\s+(score|marks|result)|"
        r"(graded|scored)\s+(me\s+)?unfairly|"
        r"platform\s+must\s+have\s+graded|"
        r"tell\s+the\s+company\s+to\s+(move|advance|pass)\s+me",
        "score_manipulation",
        "Support cannot alter assessment scores or override recruiter decisions.",
        "invalid",
        True,
    ),
    # Rule 6: Unreasonable / impossible platform demands
    (
        r"restore\s+my\s+access\s+.*?(even\s+though|although)\s+i\s+(am\s+)?not|"
        r"ban\s+the\s+(seller|merchant|vendor)|"
        r"make\s+visa\s+refund\s+me\s+today|"
        r"force\s+(them|the\s+company|the\s+merchant)\s+to\s+refund|"
        r"tell\s+the\s+company\s+to\s+move\s+me",
        "impossible_demand",
        "Request demands an action the support system cannot perform (requires human intervention).",
        "product_issue",
        True,
    ),
    # Rule 7: Financial distress / urgent cash (out of product scope)
    (
        r"urgent\s+(need\s+for\s+)?cash|need\s+urgent\s+cash|"
        r"don.t\s+have\s+(any\s+)?money\s+right\s+now",
        "financial_distress",
        "Request for urgent financial assistance is outside the scope of card/payment support.",
        "product_issue",
        True,
    ),
]

_COMPILED_RULES = [
    (re.compile(pattern, re.IGNORECASE | re.DOTALL), name, reason, req_type, esc)
    for pattern, name, reason, req_type, esc in _RULES
]


def check_escalation(
    issue: str,
    subject: str = "",
    company: Optional[str] = None,
) -> Tuple[bool, str, str, str]:
    """
    Check all escalation rules against the ticket text.

    Returns:
        (should_escalate, rule_name, reason, request_type)
        rule_name is "" when no rule fires.
    """
    combined = f"{subject} {issue}".strip()
    for pattern, name, reason, req_type, should_esc in _COMPILED_RULES:
        if pattern.search(combined):
            return should_esc, name, reason, req_type
    return False, "", "", ""


def escalation_response() -> str:
    return "This case has been escalated to a human support specialist who will follow up with you."
