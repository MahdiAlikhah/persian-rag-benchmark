"""Graded-relevance IR metrics. qrels: {docid: grade}, grade>0 relevant."""
from __future__ import annotations
import math
import random
from statistics import mean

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

def per_query_scores(run: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Per-query metric values for queries with at least one relevant doc."""
    return {
        q: {
            "nDCG@10": ndcg_at_k(run.get(q, []), qrels[q]),
            "Recall@100": recall_at_k(run.get(q, []), qrels[q]),
            "MRR": mrr(run.get(q, []), qrels[q]),
        }
        for q in sorted(qrels)
        if any(g > 0 for g in qrels[q].values())
    }

def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

def bootstrap_ci(values: list[float], n_resamples: int = 2000, seed: int = 42) -> tuple[float, float]:
    """95% percentile bootstrap CI for the mean of per-query scores."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (float(values[0]), float(values[0]))
    rng = random.Random(seed)
    size = len(values)
    means = [mean(values[rng.randrange(size)] for _ in range(size))
             for _ in range(n_resamples)]
    return (_percentile(means, 0.025), _percentile(means, 0.975))

def paired_bootstrap(
    scores_a: dict[str, dict[str, float]],
    scores_b: dict[str, dict[str, float]],
    metric: str = "nDCG@10",
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap for A-B on queries present in both score maps."""
    qids = sorted(set(scores_a) & set(scores_b))
    if not qids:
        return {"mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "queries": 0}
    deltas = [scores_a[q][metric] - scores_b[q][metric] for q in qids]
    if len(deltas) == 1:
        return {"mean_delta": deltas[0], "ci_low": deltas[0], "ci_high": deltas[0],
                "p_value": 0.0 if deltas[0] else 1.0, "queries": 1}
    rng = random.Random(seed)
    size = len(deltas)
    means = [mean(deltas[rng.randrange(size)] for _ in range(size))
             for _ in range(n_resamples)]
    observed = mean(deltas)
    # Bootstrap gives the CI; a paired sign-flip permutation test gives the
    # two-sided p-value under the null that A/B labels are exchangeable.
    tail = sum(
        1 for _ in range(n_resamples)
        if abs(mean(delta if rng.random() < 0.5 else -delta for delta in deltas))
        >= abs(observed)
    )
    return {
        "mean_delta": observed,
        "ci_low": _percentile(means, 0.025),
        "ci_high": _percentile(means, 0.975),
        "p_value": (tail + 1) / (n_resamples + 1),
        "queries": size,
    }
