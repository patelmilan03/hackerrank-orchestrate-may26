"""
retriever.py — BM25-based retrieval over the support corpus.

Builds one index per company (hackerrank, claude, visa) plus a global index.
At query time, uses the company-scoped index when the company is known, else global.
"""

from typing import List, Dict, Optional, Tuple

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    raise ImportError("rank_bm25 not installed. Run: pip install rank_bm25")


def _tokenise(text: str) -> List[str]:
    return text.lower().split()


# Points added per query token that appears in a doc's title / breadcrumbs.
# Title is worth more than breadcrumbs because it's the most specific signal.
# These are additive on top of the BM25 score, so they only matter at the margin
# — a doc that genuinely scores much higher on BM25 will still win.
_TITLE_BONUS = 8.0
_BREADCRUMB_BONUS = 3.0


def _rerank_by_title(docs: List[Dict], query_tokens: List[str]) -> List[Dict]:
    """
    Re-order retrieved docs by adding a bonus for query tokens that appear in
    each doc's title or breadcrumb path.

    BM25 only scores on body text, so a doc whose title directly names the topic
    (e.g. "Minimum Spend Rules") can be buried under a doc whose body happens to
    share surface tokens (e.g. a fraud doc that mentions "card" and "merchant").
    This bonus lifts the more precisely titled doc to the top.
    """
    query_set = set(query_tokens)
    for doc in docs:
        title_tokens = set(_tokenise(doc.get("title", "")))
        bc_tokens = set(_tokenise(" ".join(doc.get("breadcrumbs") or [])))
        title_hits = len(query_set & title_tokens)
        bc_hits = len(query_set & bc_tokens)
        doc["score"] = doc["score"] + title_hits * _TITLE_BONUS + bc_hits * _BREADCRUMB_BONUS
    return sorted(docs, key=lambda d: d["score"], reverse=True)


def build_indexes(docs: List[Dict]) -> Tuple[Dict[str, "BM25Okapi"], Dict[str, List[int]]]:
    """
    Build company-scoped + global BM25 indexes.

    Returns:
        indexes: dict mapping company name (+ "global") to BM25Okapi instance
        index_map: dict mapping company name (+ "global") to list of doc indices into docs
    """
    company_groups: Dict[str, List[int]] = {"global": []}
    for i, doc in enumerate(docs):
        company = doc["company"]
        if company not in company_groups:
            company_groups[company] = []
        company_groups[company].append(i)
        company_groups["global"].append(i)

    indexes: Dict[str, BM25Okapi] = {}
    index_map: Dict[str, List[int]] = {}

    for group_name, doc_indices in company_groups.items():
        tokenised = [_tokenise(docs[i]["bm25_text"]) for i in doc_indices]
        indexes[group_name] = BM25Okapi(tokenised)
        index_map[group_name] = doc_indices

    return indexes, index_map


def retrieve(
    query: str,
    company: Optional[str],
    docs: List[Dict],
    indexes: Dict[str, "BM25Okapi"],
    index_map: Dict[str, List[int]],
    top_k: int = 8,
) -> Tuple[List[Dict], float]:
    """
    Retrieve top_k documents most relevant to query.

    Returns:
        (results, best_score) where results is a list of doc dicts (with added 'score' key)
        and best_score is the highest BM25 score (used for out-of-scope detection).
    """
    # Select index
    group = company if (company and company in indexes) else "global"
    bm25 = indexes[group]
    doc_indices = index_map[group]

    tokens = _tokenise(query)
    if not tokens:
        return [], 0.0

    scores = bm25.get_scores(tokens)
    top_local = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    for local_idx in top_local:
        global_idx = doc_indices[local_idx]
        doc = dict(docs[global_idx])
        doc["score"] = float(scores[local_idx])
        results.append(doc)

    results = _rerank_by_title(results, tokens)
    best_score = results[0]["score"] if results else 0.0
    return results, best_score


def format_docs_for_prompt(docs: List[Dict], max_body_chars: int = 1500) -> str:
    """Format retrieved docs into the context block sent to Claude."""
    lines = []
    for i, doc in enumerate(docs, 1):
        breadcrumb_str = " > ".join(doc.get("breadcrumbs") or []) or doc.get("product_area", "")
        body_excerpt = doc["body"][:max_body_chars]
        if len(doc["body"]) > max_body_chars:
            body_excerpt += "\n[... truncated ...]"
        lines.append(
            f"[Doc {i}] Title: {doc['title']}\n"
            f"Breadcrumbs: {breadcrumb_str}\n"
            f"Company: {doc['company']}\n"
            f"---\n{body_excerpt}\n---"
        )
    return "\n\n".join(lines)
