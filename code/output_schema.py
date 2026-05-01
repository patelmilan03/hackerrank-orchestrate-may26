"""
output_schema.py — TicketOutput dataclass and incremental CSV writer.

Rows are written immediately after each ticket is processed so a crash
mid-run does not lose completed work.
"""

import csv
from dataclasses import dataclass, fields
from typing import List

VALID_STATUSES = {"replied", "escalated"}
VALID_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}

OUTPUT_FIELDNAMES = [
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
]


@dataclass
class TicketOutput:
    issue: str
    subject: str
    company: str
    response: str
    product_area: str
    status: str
    request_type: str
    justification: str

    def validate_and_fix(self) -> "TicketOutput":
        if self.status not in VALID_STATUSES:
            self.status = "escalated"
        if self.request_type not in VALID_REQUEST_TYPES:
            self.request_type = "product_issue"
        return self

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class IncrementalCSVWriter:
    """Writes one row at a time so partial results survive a crash."""

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._f, fieldnames=OUTPUT_FIELDNAMES, quoting=csv.QUOTE_ALL
        )
        self._writer.writeheader()
        self._f.flush()

    def write_row(self, output: TicketOutput) -> None:
        self._writer.writerow(output.validate_and_fix().to_dict())
        self._f.flush()  # flush after every row so it's on disk immediately

    def close(self) -> None:
        self._f.close()
        print(f"\nOutput written to: {self.path}")


def write_output(outputs: List[TicketOutput], path: str) -> None:
    """Batch write — kept for compatibility but IncrementalCSVWriter is preferred."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDNAMES, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for out in outputs:
            writer.writerow(out.validate_and_fix().to_dict())
    print(f"\nOutput written to: {path}")
