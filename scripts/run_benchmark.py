#!/usr/bin/env python3
"""Run all retrieval variants on the pooled MIRACL-fa dev subset."""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from persian_rag.tokenize import raw_tokenize, RisheTokenizer
from persian_rag.retrievers import BM25, Tfidf, rrf
from persian_rag.metrics import evaluate
from persian_rag.agent import CitationAgent

def load():
    docs = [json.loads(l) for l in open(ROOT / "data/corpus-subset.jsonl", encoding="utf-8")]
    queries = {}
    for line in open(ROOT / "data/topics-fa-dev.tsv", encoding="utf-8"):
        qid, _, q = line.rstrip("\n").partition("\t")
        if q:
            queries[qid] = q
    qrels: dict[str, dict[str, int]] = {}
    for line in open(ROOT / "data/qrels-fa-dev.tsv", encoding="utf-8"):
        p = line.split()
        if len(p) >= 4:
            qrels.setdefault(p[0], {})[p[2]] = int(p[3])
    queries = {q: t for q, t in queries.items() if q in qrels}
    return docs, queries, qrels

def run_variant(name, docs, queries, qrels, doc_tokens, query_tokens, search_fn):
    t0 = time.perf_counter()
    run = {}
    for qid, qt in query_tokens.items():
        run[qid] = [docs[i]["docid"] for i, _ in search_fn(qt)]
    elapsed = time.perf_counter() - t0
    m = evaluate(run, qrels)
    m["ms_per_query"] = round(elapsed / max(len(queries), 1) * 1000, 2)
    print(f"{name:22s} nDCG@10={m['nDCG@10']:.4f} Recall@100={m['Recall@100']:.4f} "
          f"MRR={m['MRR']:.4f} {m['ms_per_query']} ms/q")
    return m

def main():
    docs, queries, qrels = load()
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    print(f"docs={len(docs)} queries={len(queries)}")
    texts = [(d.get("title", "") + " " + d.get("text", "")).strip() for d in docs]

    tokenizers = {
        "raw": raw_tokenize,
        "rishe": RisheTokenizer(lemmatize=False),
        "rishe_lemma": RisheTokenizer(lemmatize=True),
    }
    results, indexes = {}, {}
    for tname, tok in tokenizers.items():
        dt = [tok(t) for t in texts]
        qt = {q: tok(t) for q, t in queries.items()}
        bm = BM25(dt)
        indexes[tname] = (bm, dt, qt)
        results[f"bm25_{tname}"] = run_variant(
            f"bm25_{tname}", docs, queries, qrels, dt, qt,
            lambda q, bm=bm: bm.search(q, top_k=100))

    bm, dt, qt = indexes["rishe"]
    tf = Tfidf(dt)
    results["tfidf_rishe"] = run_variant(
        "tfidf_rishe", docs, queries, qrels, dt, qt,
        lambda q: tf.search(q, top_k=100))
    results["hybrid_rrf"] = run_variant(
        "hybrid_rrf", docs, queries, qrels, dt, qt,
        lambda q: rrf([bm.search(q, 100), tf.search(q, 100)], top_k=100))

    # citation agent smoke demo on first query
    agent = CitationAgent(bm.search, docs, tokenizers["rishe"])
    # illustrative demo: first query whose top-1 hit is judged relevant
    qid0 = next(q for q in queries
                if qrels[q].get(docs[bm.search(qt[q], 1)[0][0]]["docid"], 0) > 0)
    state = agent.run(queries[qid0])
    demo = {"qid": qid0, "question": queries[qid0], "answer": state.answer,
            "citations": state.citations}

    out = {"manifest": manifest, "queries_evaluated": len(queries),
           "rishe_available": tokenizers["rishe"].available,
           "rishe_version": tokenizers["rishe"].version,
           "results": results, "agent_demo": demo}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Results — pooled MIRACL-fa dev subset (actual run)", "",
             f"Docs: {len(docs)} ({manifest['judged_docs_kept']} judged + "
             f"{manifest['distractors']} sampled distractors) · Queries: {len(queries)} · "
             f"Rishe {out['rishe_version']}", "",
             "| System | nDCG@10 | Recall@100 | MRR | ms/query |",
             "|---|---|---|---|---|"]
    for name, m in results.items():
        lines.append(f"| {name} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | "
                     f"{m['MRR']:.4f} | {m['ms_per_query']} |")
    lines += ["", "> Pooled subset, NOT full-corpus MIRACL. Numbers are inflated "
              "relative to the full corpus and not leaderboard-comparable. "
              "TF-IDF is sparse lexical retrieval, not dense embeddings.", "",
              "## Citation agent demo (extractive, no LLM)", "",
              f"Q ({demo['qid']}): {demo['question']}", "", demo["answer"]]
    (ROOT / "results/RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote results/results.json and results/RESULTS.md")

if __name__ == "__main__":
    main()
