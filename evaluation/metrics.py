"""ReliQ Evaluation Metrics: Automated proxies for factual correctness,

groundedness, citation validity, semantic relevance, and efficiency.
"""

import re
from typing import Dict, List, Any, Optional, Set


def _tokenize(text: str) -> List[str]:
    """Lowercase and extract alphanumeric word tokens."""
    return re.findall(r'\b\w+\b', text.lower())


def compute_token_overlap(prediction: str, reference: str) -> Dict[str, float]:
    """Compute token-level Precision, Recall, and F1 score against reference answer.

    Proxy Metric Note:
        Measures lexical overlap with the gold standard. Does not capture
        synonymy, but provides a deterministic lexical baseline.
    """
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)

    if not pred_tokens or not ref_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    pred_set = set(pred_tokens)
    ref_set = set(ref_tokens)

    intersection = pred_set & ref_set
    precision = len(intersection) / len(pred_set) if pred_set else 0.0
    recall = len(intersection) / len(ref_set) if ref_set else 0.0

    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = (2 * precision * recall) / (precision + recall)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_groundedness_score(prediction: str, retrieved_contexts: List[str]) -> float:
    """Compute percentage of content words in prediction that appear in retrieved context.

    Proxy Metric Note:
        Measures lexical grounding. A high score means the model's statements
        use vocabulary directly verifiable in the retrieved passages.
    """
    pred_tokens = _tokenize(prediction)
    if not pred_tokens:
        return 0.0

    # Stopwords filter to focus on substantive technical nouns/verbs
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at",
        "to", "for", "with", "by", "of", "it", "this", "that", "these", "those",
        "as", "be", "from", "which", "when", "where", "how", "what", "why", "who"
    }
    content_pred_tokens = [t for t in pred_tokens if t not in stopwords and len(t) > 2]
    if not content_pred_tokens:
        content_pred_tokens = pred_tokens

    context_text = " ".join(retrieved_contexts).lower()
    context_tokens = set(_tokenize(context_text))

    grounded_count = sum(1 for t in content_pred_tokens if t in context_tokens)
    groundedness = grounded_count / len(content_pred_tokens)
    return round(groundedness, 4)


def verify_citations(prediction: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Inspect prediction for source references (e.g. [Source 1], [Source 2], or RFC numbers).

    Returns:
        Dict with total_citations_found, valid_citations, hallucinated_citations,
        and citation_precision.
    """
    # Look for [Source X] or [X]
    source_tags = re.findall(r'\[(?:Source\s*)?(\d+)\]', prediction, re.IGNORECASE)
    detected_sources = [int(s) for s in source_tags if s.isdigit()]

    # Also check direct RFC mentions
    rfc_mentions = re.findall(r'\bRFC\s*(\d+)\b', prediction, re.IGNORECASE)
    valid_rfcs = {
        re.search(r'\bRFC\s*(\d+)\b', c.get("source_reference", ""), re.IGNORECASE).group(1)
        for c in retrieved_chunks
        if re.search(r'\bRFC\s*(\d+)\b', c.get("source_reference", ""), re.IGNORECASE)
    }

    total_citations = len(detected_sources) + len(rfc_mentions)
    if total_citations == 0:
        return {
            "has_citations": False,
            "total_citations": 0,
            "valid_citations": 0,
            "hallucinated_citations": 0,
            "citation_precision": 0.0,
            "detected_sources": [],
            "detected_rfcs": [],
        }

    max_valid_source_num = len(retrieved_chunks)
    valid_count = 0
    hallucinated_count = 0

    for s_num in detected_sources:
        if 1 <= s_num <= max_valid_source_num:
            valid_count += 1
        else:
            hallucinated_count += 1

    for rfc in rfc_mentions:
        if rfc in valid_rfcs:
            valid_count += 1
        else:
            hallucinated_count += 1

    precision = valid_count / total_citations if total_citations > 0 else 0.0

    return {
        "has_citations": True,
        "total_citations": total_citations,
        "valid_citations": valid_count,
        "hallucinated_citations": hallucinated_count,
        "citation_precision": round(precision, 4),
        "detected_sources": detected_sources,
        "detected_rfcs": rfc_mentions,
    }


def compute_relevance_score(query: str, prediction: str, embedder) -> float:
    """Compute cosine similarity between query and generated prediction using embeddings."""
    if not query.strip() or not prediction.strip():
        return 0.0

    embs = embedder.encode([query, prediction], normalize_embeddings=True)
    # Dot product of normalized vectors = cosine similarity
    similarity = float(embs[0] @ embs[1])
    return round(max(0.0, similarity), 4)
