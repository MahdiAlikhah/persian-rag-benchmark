#!/usr/bin/env python3
"""v2: dense e5-small + BM25-lemma/dense RRF hybrid + cross-encoder
rerank of hybrid top-50, on the SAME pooled MIRACL-fa subset as v1.
Merges into results/results.json (v1 preserved) and rewrites RESULTS.md
with v1+v2 tables. Latency = sequential per-query wall time on CPU
(single-query encode), after warmup; doc indexing reported separately.
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from persian_rag.tokenize import RisheTokenizer
from persian_rag.retrievers import BM25, rrf
from persian_rag.metrics import evaluate
from persian_rag.dense import DenseRetriever, CrossEncoderReranker, DENSE_MODEL, RERANK_MODEL
from run_benchmark import load  # scripts/ is on sys.path when run directly


def main():
    docs, queries, qrels = load()
    texts = [(d.get("title", "") + " " + d.get("text", "")).strip() for d in docs]
    print(f"docs={len(docs)} queries={len(queries)}", flush=True)

    tok = RisheTokenizer(lemmatize=True)
    assert tok.available, "rishe required for BM25-lemma arm"
    bm = BM25([tok(t) for t in texts])
    q_tokens = {q: tok(t) for q, t in queries.items()}

    dense = DenseRetriever(cache_dir=ROOT / "data/cache")
    dense.index(texts)
    print(f"dense index: {dense.index_s:.1f}s from_cache={dense.from_cache} "
          f"shape={dense.doc_vecs.shape}", flush=True)
    reranker = CrossEncoderReranker()
    print(f"models loaded: dense {dense.model_load_s:.1f}s "
          f"reranker {reranker.model_load_s:.1f}s", flush=True)

    # warmup (excluded from latency)
    q0 = next(iter(queries.values()))
    dense.search(q0, 10)
    reranker.rerank(q0, [(0, 0.0), (1, 0.0)], texts, top_n=2)

    runs = {"dense_e5": {}, "hybrid_bm25lemma_dense_rrf": {},
            "hybrid_rerank50": {}}
    stage_s = {"bm25": 0.0, "dense": 0.0, "rrf": 0.0, "rerank": 0.0}
    bm25_run = {}
    progress_path = ROOT / "data/cache/v2-progress.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    if progress_path.exists():
        prog = json.loads(progress_path.read_text())
        runs, stage_s, bm25_run = prog["runs"], prog["stage_s"], prog["bm25_run"]
        print(f"resuming: {len(bm25_run)} queries cached", flush=True)
    for n, (qid, qtext) in enumerate(queries.items(), 1):
        if qid in bm25_run:
            continue
        t0 = time.perf_counter()
        bm_hits = bm.search(q_tokens[qid], top_k=100)
        t1 = time.perf_counter()
        de_hits = dense.search(qtext, top_k=100)
        t2 = time.perf_counter()
        hy_hits = rrf([bm_hits, de_hits], top_k=100)
        t3 = time.perf_counter()
        rr_hits = reranker.rerank(qtext, hy_hits, texts, top_n=50)
        t4 = time.perf_counter()
        stage_s["bm25"] += t1 - t0
        stage_s["dense"] += t2 - t1
        stage_s["rrf"] += t3 - t2
        stage_s["rerank"] += t4 - t3
        bm25_run[qid] = [docs[i]["docid"] for i, _ in bm_hits]
        runs["dense_e5"][qid] = [docs[i]["docid"] for i, _ in de_hits]
        runs["hybrid_bm25lemma_dense_rrf"][qid] = [docs[i]["docid"] for i, _ in hy_hits]
        runs["hybrid_rerank50"][qid] = [docs[i]["docid"] for i, _ in rr_hits]
        if n % 25 == 0:
            progress_path.write_text(json.dumps(
                {"runs": runs, "stage_s": stage_s, "bm25_run": bm25_run}))
            print(f"  {n}/{len(queries)} queries", flush=True)
    progress_path.write_text(json.dumps(
        {"runs": runs, "stage_s": stage_s, "bm25_run": bm25_run}))

    nq = len(queries)
    ms = {k: round(v / nq * 1000, 2) for k, v in stage_s.items()}
    latency = {
        "dense_e5": ms["dense"],
        "hybrid_bm25lemma_dense_rrf": round(ms["bm25"] + ms["dense"] + ms["rrf"], 2),
        "hybrid_rerank50": round(ms["bm25"] + ms["dense"] + ms["rrf"] + ms["rerank"], 2),
    }
    # sanity: recomputed BM25-lemma must match v1
    bm_m = evaluate(bm25_run, qrels)
    print(f"bm25_rishe_lemma (recomputed) nDCG@10={bm_m['nDCG@10']:.4f}", flush=True)

    results = {}
    for name, run in runs.items():
        m = evaluate(run, qrels)
        m["ms_per_query"] = latency[name]
        results[name] = m
        print(f"{name:28s} nDCG@10={m['nDCG@10']:.4f} "
              f"Recall@100={m['Recall@100']:.4f} MRR={m['MRR']:.4f} "
              f"{m['ms_per_query']} ms/q", flush=True)

    v2 = {
        "dense_model": DENSE_MODEL, "rerank_model": RERANK_MODEL,
        "embedding_dim": int(dense.doc_vecs.shape[1]),
        "doc_index_s": round(dense.index_s, 2),
        "doc_index_from_cache": dense.from_cache,
        "model_load_s": {"dense": round(dense.model_load_s, 2),
                         "reranker": round(reranker.model_load_s, 2)},
        "stage_ms_per_query": ms,
        "cpu_count": os.cpu_count(),
        "inference": "ONNX Runtime CPU, qint8 AVX512-VNNI exports",
        "bm25_rishe_lemma_recomputed": bm_m,
        "results": results,
        "notes": ("Same pooled subset/queries/qrels as v1. e5 query:/passage: "
                  "prefixes, title+text, model truncation at 256 tokens. "
                  "Rerank reorders hybrid top-50 only; Recall@100 unchanged "
                  "by construction. Latency sequential single-query CPU "
                  "after warmup; indexing excluded."),
    }

    out_path = ROOT / "results/results.json"
    out = json.loads(out_path.read_text(encoding="utf-8"))
    out["v2"] = v2
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    manifest = out["manifest"]
    lines = ["# Results — pooled MIRACL-fa dev subset (actual runs)", "",
             f"Docs: {len(docs)} ({manifest['judged_docs_kept']} judged + "
             f"{manifest['distractors']} sampled distractors) · "
             f"Queries: {len(queries)} · Rishe {out['rishe_version']}", "",
             "## v1 — lexical", "",
             "| System | nDCG@10 | Recall@100 | MRR | ms/query |",
             "|---|---|---|---|---|"]
    for name, m in out["results"].items():
        lines.append(f"| {name} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | "
                     f"{m['MRR']:.4f} | {m['ms_per_query']} |")
    lines += ["", "## v2 — dense + hybrid + rerank", "",
              f"Dense: `{DENSE_MODEL}` ({v2['embedding_dim']}d, exact cosine, "
              f"doc indexing {v2['doc_index_s']}s first run, cached thereafter). "
              f"Reranker: `{RERANK_MODEL}` on hybrid top-50. "
              f"CPU: {v2['cpu_count']} cores, ONNX Runtime qint8 "
              f"AVX512-VNNI. Latency is sequential "
              "single-query wall time after warmup; indexing excluded.", "",
              "| System | nDCG@10 | Recall@100 | MRR | ms/query |",
              "|---|---|---|---|---|"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | "
                     f"{m['MRR']:.4f} | {m['ms_per_query']} |")
    lines += ["", f"Stage latency ms/query: BM25-lemma {ms['bm25']}, "
              f"dense encode+search {ms['dense']}, RRF {ms['rrf']}, "
              f"rerank-50 {ms['rerank']}.", "",
              "> Pooled subset, NOT full-corpus MIRACL. Numbers are inflated "
              "relative to the full corpus and not leaderboard-comparable; "
              "only between-system comparison on this subset is valid. "
              "TF-IDF (v1) is sparse lexical, not dense. Reranking reorders "
              "the hybrid top-50, so its Recall@100 equals the hybrid's by "
              "construction. Doc text truncated at the embedding model's "
              "256-token limit; reranker pairs likewise truncated at 256 "
              "tokens. Quantized (qint8) inference may differ slightly "
              "from fp32. Latency measured on a shared/throttled CPU, "
              "indicative only.", "",
              "## Citation agent demo (extractive, no LLM)", "",
              f"Q ({out['agent_demo']['qid']}): {out['agent_demo']['question']}",
              "", out["agent_demo"]["answer"]]
    (ROOT / "results/RESULTS.md").write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")
    print("wrote results/results.json (v2 merged) and results/RESULTS.md")


if __name__ == "__main__":
    main()
