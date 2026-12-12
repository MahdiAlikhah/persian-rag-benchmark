"""Deterministic, lexical generation/faithfulness checks for Persian RAG.

This is deliberately not an LLM judge. It measures whether the content
tokens in each answer sentence appear in its cited documents (or in the
retrieved set when the answer has no citations). High token overlap is
evidence of grounding, not proof of entailment; numbers, negation, and
entity swaps can still fool it.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from statistics import mean

from .tokenize import RisheTokenizer

_SENTENCE_END = re.compile(r"(?<=[.!؟?])\s+|\n+")
_CITATION = re.compile(r"\[([^\[\]]+)\]")

# ponytail: small Persian stopword set because content-token overlap would
# otherwise reward boilerplate words such as است/در/به. Expand from a
# corpus IDF table if this becomes a calibrated judge.
_STOPWORDS = {
    "است", "در", "به", "از", "و", "که", "این", "آن", "با", "برای",
    "بر", "تا", "هم", "را", "شد", "می‌شود", "می‌شود.", "بود", "هست",
    "های", "ها", "های.", "است.", "را.", "در.", "به.", "از.", "و.",
}


def split_sentences(answer: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_END.split(answer) if part.strip()]


def extract_citations(sentence: str) -> list[str]:
    citations: list[str] = []
    for group in _CITATION.findall(sentence):
        for piece in group.split(","):
            docid = piece.strip()
            if docid:
                citations.append(docid)
    return citations


def _content_tokens(text: str, tokenizer: Callable[[str], list[str]]) -> set[str]:
    return {
        token for token in tokenizer(text)
        if token and token not in _STOPWORDS and any(ch.isalnum() for ch in token)
    }


def _support_score(claim_tokens: set[str], evidence_tokens: set[str]) -> float:
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


def score_answer(
    answer: str,
    retrieved_docs: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
    tokenizer: Callable[[str], list[str]] | None = None,
    *,
    support_threshold: float = 0.60,
) -> dict:
    """Score one answer against retrieved document text keyed by docid.

    Citation validity is checked against ``retrieved_docs`` when supplied.
    Without a corpus, citations are counted but cannot be marked invalid.
    """
    docs = dict(retrieved_docs or {})
    tok = tokenizer or RisheTokenizer(lemmatize=True)
    doc_tokens = {docid: _content_tokens(text, tok) for docid, text in docs.items()}
    all_evidence = set().union(*doc_tokens.values()) if doc_tokens else set()

    claims = []
    cited_docids: set[str] = set()
    invalid_citations: set[str] = set()
    supported_count = 0
    total_support = 0.0

    for paragraph in re.split(r"\n\s*\n", answer):
        paragraph_citations = extract_citations(paragraph)
        # ponytail: a citations-only paragraph attaches to the previous claim
        # (generators emit "[docid]" on its own line after the sentence).
        if claims and not _content_tokens(_CITATION.sub(" ", paragraph), tok):
            prev = claims[-1]
            prev_tokens = _content_tokens(_CITATION.sub(" ", prev["sentence"]), tok)
            valid = [d for d in paragraph_citations if d in doc_tokens]
            evidence = (
                set().union(*(doc_tokens[d] for d in valid)) if valid else all_evidence
            )
            new_support = _support_score(prev_tokens, evidence)
            supported_count += (new_support >= support_threshold) - prev["supported"]
            total_support += new_support - prev["support"]
            prev["citations"] = paragraph_citations
            prev["support"] = new_support
            prev["supported"] = new_support >= support_threshold
            prev["matched_tokens"] = len(prev_tokens & evidence)
            if docs:
                prev["invalid_citations"] = [d for d in paragraph_citations if d not in docs]
                invalid_citations.update(prev["invalid_citations"])
            cited_docids.update(paragraph_citations)
            continue
        for sentence in split_sentences(paragraph):
            # strip citations before tokenizing: a bare "[docid]" line is
            # not a claim, and docid tokens must not inflate support.
            claim_tokens = _content_tokens(_CITATION.sub(" ", sentence), tok)
            if not claim_tokens:
                continue
            # ponytail: generators cite at paragraph end; propagate those
            # citations to every sentence in the paragraph. A sentence with
            # its own citations still uses only its own.
            citations = extract_citations(sentence) or paragraph_citations
            cited_docids.update(citations)
            if docs:
                invalid = [docid for docid in citations if docid not in docs]
                invalid_citations.update(invalid)
            else:
                invalid = []

            valid_citations = [docid for docid in citations if docid in doc_tokens]
            evidence = (
                set().union(*(doc_tokens[docid] for docid in valid_citations))
                if valid_citations else all_evidence
            )
            support = _support_score(claim_tokens, evidence)
            supported = support >= support_threshold
            supported_count += supported
            total_support += support
            claims.append({
                "sentence": sentence,
                "citations": citations,
                "invalid_citations": invalid,
                "support": support,
                "supported": supported,
                "content_tokens": len(claim_tokens),
                "matched_tokens": len(claim_tokens & evidence),
            })

    claim_count = len(claims)
    return {
        "claims": claims,
        "claim_count": claim_count,
        "supported_claims": supported_count,
        "faithfulness": supported_count / claim_count if claim_count else 0.0,
        "mean_support": total_support / claim_count if claim_count else 0.0,
        "citation_count": sum(len(c["citations"]) for c in claims),
        "invalid_citation_count": sum(len(c["invalid_citations"]) for c in claims),
        "invalid_citations": sorted(invalid_citations),
        "cited_docids": sorted(cited_docids),
        "citation_coverage": (
            sum(1 for c in claims if c["citations"]) / claim_count if claim_count else 0.0
        ),
    }


def evaluate_answers(
    answers: Mapping[str, str],
    retrieved_by_query: Mapping[str, Mapping[str, str] | Iterable[tuple[str, str]]] | None = None,
    tokenizer: Callable[[str], list[str]] | None = None,
) -> dict:
    """Aggregate faithfulness over answers: {query_id: answer_text}."""
    retrieved_by_query = retrieved_by_query or {}
    per_query = {
        qid: score_answer(answer, retrieved_by_query.get(qid), tokenizer)
        for qid, answer in answers.items()
    }
    values = [result["faithfulness"] for result in per_query.values()]
    return {
        "answers": len(per_query),
        "claims": sum(result["claim_count"] for result in per_query.values()),
        "faithfulness": mean(values) if values else 0.0,
        "mean_support": mean(result["mean_support"] for result in per_query.values()) if values else 0.0,
        "citation_coverage": mean(result["citation_coverage"] for result in per_query.values()) if values else 0.0,
        "invalid_citations": sum(result["invalid_citation_count"] for result in per_query.values()),
        "per_query": per_query,
    }
