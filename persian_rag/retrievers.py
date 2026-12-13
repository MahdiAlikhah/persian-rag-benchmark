"""BM25, TF-IDF cosine, and RRF hybrid. Pure Python + stdlib only."""
from __future__ import annotations
import math
from collections import Counter, defaultdict

class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_len = [len(d) for d in docs]
        self.avg_len = sum(self.doc_len) / max(len(docs), 1)
        self.tf = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t in set(d):
                self.postings[t].append(i)

    def search(self, query: list[str], top_k: int = 100) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in query:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings[term]:
                tf = self.tf[i][term]
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

class Tfidf:
    """Word TF-IDF cosine. This is sparse lexical retrieval, NOT dense embeddings."""
    def __init__(self, docs: list[list[str]]):
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t in set(d):
                self.postings[t].append(i)

    def _vec(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0) for t, c in tf.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: list[str], top_k: int = 100) -> list[tuple[int, float]]:
        qv = self._vec(query)
        scores: dict[int, float] = defaultdict(float)
        for term, qw in qv.items():
            for i in self.postings.get(term, []):
                scores[i] += qw * self.vecs[i].get(term, 0.0)
        return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

def rrf(
    rankings: list[list[tuple[int, float]]],
    top_k: int = 100,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must have one value per ranking")
    scores: dict[int, float] = defaultdict(float)
    for ranking_index, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else float(weights[ranking_index])
        for rank, (doc, _) in enumerate(ranking, start=1):
            scores[doc] += weight / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

def score_fusion(
    bm_hits: list[tuple[int, float]],
    dense_hits: list[tuple[int, float]],
    w_dense: float,
    top_k: int = 100,
    norm: str = "minmax",
) -> list[tuple[int, float]]:
    """Weighted score fusion of BM25 + dense rankings.

    Each system's scores are normalized over its own top-K (missing doc = 0
    after normalization), then combined as
    ``(1 - w_dense) * bm + w_dense * dense``. ``norm`` is one of
    ``"minmax"`` ([0, 1]; default — the variant whose gain survived in
    v0.2), ``"max"`` (score / max), or ``"zscore"`` ((s-mean)/std shifted
    so the worst observed score is 0).

    Unlike RRF this keeps score magnitudes, which is exactly why it can
    beat dense alone where RRF cannot: dense confidence is informative.
    """
    def normalized(hits: list[tuple[int, float]]) -> dict[int, float]:
        if not hits:
            return {}
        vals = [s for _, s in hits]
        if norm == "max":
            hi = max(vals) or 1.0
            return {d: s / hi for d, s in hits}
        if norm == "zscore":
            mu = sum(vals) / len(vals)
            sd = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
            z = {d: (s - mu) / sd for d, s in hits}
            floor = min(z.values())
            return {d: v - floor for d, v in z.items()}
        if norm != "minmax":
            raise ValueError(f"unknown norm: {norm!r} (want minmax|max|zscore)")
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        return {d: (s - lo) / span for d, s in hits}

    nb, nd = normalized(bm_hits), normalized(dense_hits)
    fused = [
        (d, (1.0 - w_dense) * nb.get(d, 0.0) + w_dense * nd.get(d, 0.0))
        for d in set(nb) | set(nd)
    ]
    return sorted(fused, key=lambda x: -x[1])[:top_k]
