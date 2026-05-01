"""
corpus.py — Load and parse all markdown support documents from the data/ directory.

Each document is parsed for YAML frontmatter (title, breadcrumbs, source_url) and
the markdown body. Returns a flat list of dicts ready for BM25 indexing.
"""

import os
import re
from pathlib import Path
from typing import List, Dict

try:
    import yaml
except ImportError:
    yaml = None


COMPANY_DIRS = {
    "hackerrank": "hackerrank",
    "claude": "claude",
    "visa": "visa",
}

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
IMAGE_RE = re.compile(r"!\[.*?\]\(.*?\)")
HTML_TAG_RE = re.compile(r"<[^>]+>")


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    """Extract YAML frontmatter and return (metadata, body)."""
    match = FRONTMATTER_RE.match(content)
    if not match:
        return {}, content
    raw_yaml = match.group(1)
    body = content[match.end():]
    if yaml:
        try:
            meta = yaml.safe_load(raw_yaml) or {}
        except Exception:
            meta = {}
    else:
        meta = _parse_yaml_simple(raw_yaml)
    return meta, body


def _parse_yaml_simple(raw: str) -> dict:
    """Minimal YAML parser fallback (handles simple key: value and lists)."""
    result = {}
    for line in raw.splitlines():
        if ":" in line and not line.startswith(" ") and not line.startswith("-"):
            key, _, val = line.partition(":")
            result[key.strip()] = val.strip().strip('"').strip("'")
    return result


def _clean_body(body: str) -> str:
    """Strip images, HTML tags, and collapse excessive whitespace."""
    body = IMAGE_RE.sub("", body)
    body = HTML_TAG_RE.sub("", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def _infer_product_area(meta: dict, filepath: Path, company: str) -> str:
    """Derive a product_area label from breadcrumbs or directory path."""
    breadcrumbs = meta.get("breadcrumbs") or []
    if breadcrumbs and isinstance(breadcrumbs, list) and len(breadcrumbs) > 0:
        return breadcrumbs[0].lower().replace(" ", "_").replace("-", "_")
    # Fall back to first subdirectory under the company root
    parts = filepath.parts
    try:
        company_idx = next(i for i, p in enumerate(parts) if p == company)
        if company_idx + 1 < len(parts):
            return parts[company_idx + 1].lower().replace("-", "_")
    except StopIteration:
        pass
    return "general_support"


def load_corpus(data_dir: str) -> List[Dict]:
    """
    Walk data_dir and load every .md file (skipping index.md files).
    Returns a list of document dicts with keys:
        company, product_area, breadcrumbs, title, body, bm25_text, filepath
    """
    data_path = Path(data_dir)
    docs = []

    for company_key, company_folder in COMPANY_DIRS.items():
        company_path = data_path / company_folder
        if not company_path.exists():
            continue

        for md_file in sorted(company_path.rglob("*.md")):
            # Skip index files — they're tables of contents, not support articles
            if md_file.name.lower() == "index.md":
                continue

            try:
                content = md_file.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue

            meta, body = _parse_frontmatter(content)
            body = _clean_body(body)

            if not body:
                continue

            title = meta.get("title", "") or md_file.stem.replace("-", " ").replace("_", " ")
            breadcrumbs = meta.get("breadcrumbs") or []
            product_area = _infer_product_area(meta, md_file, company_folder)

            # BM25 text: title + breadcrumbs + body (title/breadcrumbs repeated for weight)
            breadcrumb_str = " ".join(breadcrumbs) if breadcrumbs else ""
            bm25_text = f"{title} {title} {breadcrumb_str} {breadcrumb_str} {body}"

            docs.append({
                "company": company_key,
                "product_area": product_area,
                "breadcrumbs": breadcrumbs,
                "title": title,
                "body": body,
                "bm25_text": bm25_text,
                "filepath": str(md_file),
            })

    return docs


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    docs = load_corpus(data_dir)
    companies = {}
    for d in docs:
        companies[d["company"]] = companies.get(d["company"], 0) + 1
    print(f"Loaded {len(docs)} documents: {companies}")
