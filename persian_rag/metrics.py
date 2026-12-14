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

# --- Multi-evidence metrics (v0.3) --------------------------------------------
# Inspired by Complete Evidence Recall in arXiv:2612.15075 (Persian/English
# insurance graph RAG). These need annotated evidence sets; they must NOT be
# computed from MIRACL qrels, whose relevant docs are alternatives, not
# jointly required pieces.
#
# An evidence set is a list of slots; each slot is one required fact/role and
# carries the docids that can satisfy it (alternatives within a slot).
# Accepted slot forms:
#   "d1"                                 # flat set, 1 docid/slot
#   ["d1", {"d1_alt"}, ["d2", "d2_alt"]] # slot as collection of alternatives
#   {"acceptable_docids": [...], "primary": True}
# A full annotation record {"evidence_slots": [...]} is accepted too.
# See docs/V0.3-MULTI-EVIDENCE.md for definitions and annotation schema.

def _evidence_slots(evidence) -> list[dict]:
    """Normalize an evidence set to [{'docids': set, 'primary': bool}, ...]."""
    if isinstance(evidence, dict):
        evidence = evidence.get("evidence_slots", [])
    slots = []
    for item in evidence or []:
        if isinstance(item, str):
            slots.append({"docids": {item}, "primary": False})
        elif isinstance(item, dict):
            docids = item.get("acceptable_docids") or item.get("docids") or []
            slots.append({"docids": set(docids),
                          "primary": bool(item.get("primary"))})
        else:  # set/list/tuple of alternative docids for one slot
            slots.append({"docids": set(item), "primary": False})
    return slots

def _top_k_set(ranked_docids: list[str], k: int) -> set[str]:
    if k <= 0:
        raise ValueError("k must be positive")
    seen: list[str] = []
    for d in ranked_docids:  # duplicates keep first rank, don't consume slots
        if d not in seen:
            seen.append(d)
            if len(seen) == k:
                break
    return set(seen)

def _satisfied_slots(ranked_docids, evidence, k) -> tuple[int, int, list[dict]]:
    slots = _evidence_slots(evidence)
    if not slots:
        raise ValueError("empty evidence set: annotate at least one slot")
    if any(not s["docids"] for s in slots):
        raise ValueError("evidence slot with no acceptable docids")
    top = _top_k_set(ranked_docids, k)
    # One doc may satisfy several slots if it genuinely contains several
    # required facts (annotator lists it in each); that is intentional.
    satisfied = sum(1 for s in slots if s["docids"] & top)
    return satisfied, len(slots), slots

def evidence_recall_at_k(ranked_docids: list[str], evidence, k: int = 10) -> float:
    """Fraction of required evidence slots satisfied within top-k (0..1)."""
    satisfied, total, _ = _satisfied_slots(ranked_docids, evidence, k)
    return satisfied / total

def cer_at_k(ranked_docids: list[str], evidence, k: int = 10) -> float:
    """Complete Evidence Recall for one query: 1.0 iff every required slot
    is satisfied within top-k, else 0.0. Mean over queries = CER@k."""
    satisfied, total, _ = _satisfied_slots(ranked_docids, evidence, k)
    return 1.0 if satisfied == total else 0.0

def near_complete_at_k(ranked_docids: list[str], evidence, k: int = 10) -> float:
    """Diagnostic: 1.0 iff at most one required slot is missing in top-k.
    Separates 'one clause away' from 'evidence scattered' failures."""
    satisfied, total, _ = _satisfied_slots(ranked_docids, evidence, k)
    return 1.0 if total - satisfied <= 1 else 0.0

def primary_passage_recall_at_k(ranked_docids: list[str], evidence,
                                k: int = 10) -> float:
    """1.0 iff the slot flagged primary is satisfied within top-k (the
    main passage, cf. PPR in arXiv:2612.15075). Raises if no slot is
    flagged primary, so PPR is never silently computed on a guess."""
    slots = _evidence_slots(evidence)
    primary = [s for s in slots if s["primary"]]
    if len(primary) != 1:
        raise ValueError("exactly one evidence slot must be flagged primary")
    return 1.0 if primary[0]["docids"] & _top_k_set(ranked_docids, k) else 0.0

def evaluate_evidence(run: dict[str, list[str]], evidence: dict,
                      ks: tuple[int, ...] = (5, 10)) -> dict[str, float]:
    """Aggregate multi-evidence metrics over annotated queries.

    Queries with empty evidence sets are skipped and counted in
    ``skipped_empty`` rather than scored as 0. PPR is reported only over
    queries with exactly one primary slot (``ppr_queries`` says how many).
    """
    qids, skipped = [], 0
    for q, ev in evidence.items():
        if _evidence_slots(ev):
            qids.append(q)
        else:
            skipped += 1
    out: dict[str, float] = {"queries": len(qids), "skipped_empty": skipped}
    if not qids:
        return out
    for k in ks:
        out[f"CER@{k}"] = sum(cer_at_k(run.get(q, []), evidence[q], k)
                               for q in qids) / len(qids)
        out[f"EvidenceRecall@{k}"] = sum(
            evidence_recall_at_k(run.get(q, []), evidence[q], k)
            for q in qids) / len(qids)
        out[f"NearComplete@{k}"] = sum(
            near_complete_at_k(run.get(q, []), evidence[q], k)
            for q in qids) / len(qids)
        ppr_qids = [q for q in qids
                    if sum(s["primary"] for s in _evidence_slots(evidence[q])) == 1]
        if ppr_qids:
            out[f"PPR@{k}"] = sum(
                primary_passage_recall_at_k(run.get(q, []), evidence[q], k)
                for q in ppr_qids) / len(ppr_qids)
    out["ppr_queries"] = len([q for q in qids
                              if sum(s["primary"]
                                     for s in _evidence_slots(evidence[q])) == 1])
    return out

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
