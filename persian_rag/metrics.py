"""Graded-relevance IR metrics. qrels: {docid: grade}, grade>0 relevant."""
from __future__ import annotations
import math

def ndcg_at_k(ranked_docids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** qrels.get(d, 0) - 1) / math.log2(i + 2)
              for i, d in enumerate(ranked_docids[:k]) if qrels.get(d, 0) > 0)
    ideal = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0

def recall_at_k(ranked_docids: list[str], qrels: dict[str, int], k: int = 100) -> float:
    relevant = {d for d, g in qrels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked_docids[:k])) / len(relevant)

def mrr(ranked_docids: list[str], qrels: dict[str, int]) -> float:
    for i, d in enumerate(ranked_docids, start=1):
        if qrels.get(d, 0) > 0:
            return 1.0 / i
    return 0.0

def evaluate(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    qids = [q for q in qrels if any(g > 0 for g in qrels[q].values())]
    if not qids:
        return {"nDCG@10": 0.0, "Recall@100": 0.0, "MRR": 0.0, "queries": 0}
    return {
        "nDCG@10": sum(ndcg_at_k(run.get(q, []), qrels[q]) for q in qids) / len(qids),
        "Recall@100": sum(recall_at_k(run.get(q, []), qrels[q]) for q in qids) / len(qids),
        "MRR": sum(mrr(run.get(q, []), qrels[q]) for q in qids) / len(qids),
        "queries": len(qids),
    }
