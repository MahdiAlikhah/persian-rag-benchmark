#!/usr/bin/env python3
"""Insurance evidence pilot (v0.3, clause-structured corpus).

Loads data/insurance-corpus.jsonl (built by
scripts/download_insurance_corpus.py), runs three baselines
(BM25+Rishe-lemma, dense e5-small, min-max score fusion w_dense=0.80)
over the 30 authored questions in
results/evidence-insurance-pilot-v0.3.jsonl, and reports the v0.3
multi-evidence metrics (CER/ER/PPR/NearComplete at k=5,10) plus the
multi-slot yield gate (>=30% of questions genuinely needing >=2 slots).

Status: annotations are machine-authored (annotator field on each
record), human review pending. Nothing here is published.
Writes results/insurance-baseline-runs-v0.3.json (runs + metrics).

Prerequisites: data/insurance-corpus.jsonl; dense extras for the dense
and fusion systems (BM25-only still runs without them).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from persian_rag.metrics import evaluate_evidence  # noqa: E402

PILOT = ROOT / "results/evidence-insurance-pilot-v0.3.jsonl"
CORPUS = ROOT / "data/insurance-corpus.jsonl"
OUT = ROOT / "results/insurance-baseline-runs-v0.3.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-dense", action="store_true",
                    help="BM25 only (dense extras not installed)")
    args = ap.parse_args()

    docs = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = [(d.get("title", "") + " " + d.get("text", "")).strip() for d in docs]
    docids = [d["docid"] for d in docs]
    records = [json.loads(l) for l in PILOT.read_text(encoding="utf-8").splitlines() if l.strip()]
    queries = {r["qid"]: r["query"] for r in records}
    evidence = {r["qid"]: r for r in records}

    # validate annotations against the corpus (schema gate)
    valid = set(docids)
    for r in records:
        slots = r["evidence_slots"]
        primaries = sum(1 for s in slots if s.get("primary"))
        assert primaries == 1, f"{r['qid']}: {primaries} primaries"
        assert 1 <= len(slots) <= 4, f"{r['qid']}: {len(slots)} slots"
        for s in slots:
            assert s["acceptable_docids"], f"{r['qid']}: empty slot"
            for d in s["acceptable_docids"]:
                assert d in valid, f"{r['qid']}: unknown docid {d}"
    multi = sum(1 for r in records if len(r["evidence_slots"]) >= 2)
    print(f"annotations valid: {len(records)} questions, "
          f"{multi} multi-slot ({multi/len(records):.0%} >= 30% gate)")

    from persian_rag.retrievers import BM25, score_fusion
    from persian_rag.tokenize import RisheTokenizer
    tok = RisheTokenizer(lemmatize=True)
    assert tok.available, "rishe required"
    t0 = time.perf_counter()
    bm25 = BM25([tok(t) for t in texts])
    bm25_scores = {q: bm25.search(tok(text), top_k=100)
                   for q, text in queries.items()}
    systems = {"bm25_lemma": {q: [docids[i] for i, _ in hits]
                              for q, hits in bm25_scores.items()}}
    print(f"bm25 indexed+searched in {(time.perf_counter()-t0):.1f}s")

    if not args.skip_dense:
        from persian_rag.dense import DenseRetriever
        dense = DenseRetriever(cache_dir=ROOT / "data/cache")
        dense.index(texts)
        dense_scores = {q: dense.search(text, top_k=100)
                        for q, text in queries.items()}
        systems["dense_e5"] = {q: [docids[i] for i, _ in hits]
                               for q, hits in dense_scores.items()}
        systems["fusion_w80"] = {}
        for q in queries:
            hits = score_fusion(bm25_scores[q], dense_scores[q],
                                w_dense=0.80, top_k=100)
            systems["fusion_w80"][q] = [docids[i] for i, _ in hits]

    metrics = {}
    for name, run in systems.items():
        m = evaluate_evidence(run, evidence, ks=(5, 10))
        metrics[name] = {k: round(v, 4) if isinstance(v, float) else v
                         for k, v in m.items()}
        print(f"{name:12s} CER@5={m['CER@5']:.4f} ER@5={m['EvidenceRecall@5']:.4f} "
              f"PPR@5={m.get('PPR@5', float('nan')):.4f} | CER@10={m['CER@10']:.4f} "
              f"ER@10={m['EvidenceRecall@10']:.4f} PPR@10={m.get('PPR@10', float('nan')):.4f}")

    OUT.write_text(json.dumps({
        "corpus": "data/insurance-corpus.jsonl",
        "date": time.strftime("%Y-%m-%d"),
        "rishe_version": tok.version,
        "metrics": metrics,
        "runs": systems,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
