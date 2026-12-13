#!/usr/bin/env python3
"""v0.2 experiment batch on the SAME pooled MIRACL-fa dev subset as v0.1/v2.

1. Reproduce anchors: BM25 raw / Rishe / Rishe-lemma recomputed from scratch;
   dense e5-small re-run against the cached doc embeddings (fingerprint-checked,
   never silently re-indexed); hybrid + hybrid-rerank anchors evaluated from the
   cached v2 runs in data/cache/v2-progress.json.
2. Weighted RRF sweep (dense weight 0.50..0.95) between BM25+Rishe-lemma and
   dense, plus a min-max-normalized weighted score-fusion sweep as a secondary
   check. Paired bootstrap (10k resamples, seed 42) of per-query nDCG@10
   difference vs dense alone.
3. Cross-encoder rerank of dense-only top-50 (same model/config as v2:
   qint8 ONNX, batch_size=8, 256-token truncation), checkpointed/resumable in
   data/cache/v0.2-progress.json.
4. Per-query error analysis by computable query features.

Writes NEW files only: results/RESULTS-v0.2.md + results/results-v0.2.json.
Does not touch results/results.json or results/RESULTS.md (v0.1).
Latency: sequential single-query wall time on this CPU, after warmup,
indexing/model-load excluded. Indicative only (shared CPU).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "run_benchmark", ROOT / "scripts" / "run_benchmark.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
load = _mod.load
from persian_rag.tokenize import raw_tokenize, RisheTokenizer  # noqa: E402
from persian_rag.retrievers import BM25, rrf, score_fusion  # noqa: E402
from persian_rag.metrics import evaluate, ndcg_at_k, recall_at_k, mrr  # noqa: E402
from persian_rag.dense import (  # noqa: E402
    DenseRetriever, CrossEncoderReranker, DENSE_MODEL, RERANK_MODEL, fingerprint)

CACHE = ROOT / "data/cache"
RUNS_CACHE = CACHE / "v0.2-runs.json"
PROGRESS = CACHE / "v0.2-progress.json"
WEIGHTS = [round(0.50 + 0.05 * i, 2) for i in range(10)]  # 0.50..0.95
BOOT_N, BOOT_SEED = 10000, 42

COLLOQUIAL = {"چیه", "چطوری", "چجوری", "میشه", "نمیشه", "واسه", "اینا",
              "اونا", "کیه", "میخوام", "نمیخوام", "همینه", "چقد", "کجاس"}


def per_query(run, qrels, qids):
    return {
        "nDCG@10": np.array([ndcg_at_k(run[q], qrels[q]) for q in qids]),
        "Recall@100": np.array([recall_at_k(run[q], qrels[q]) for q in qids]),
        "MRR": np.array([mrr(run[q], qrels[q]) for q in qids]),
    }


def bootstrap_diff(a, b):
    """Paired bootstrap of mean(a-b) over queries."""
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(diff), size=(BOOT_N, len(diff)))
    means = diff[idx].mean(axis=1)
    p = 2 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {
        "mean_diff": float(diff.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "p_two_sided": min(p, 1.0),
        "n_resamples": BOOT_N, "seed": BOOT_SEED,
    }


def compute_runs(docs, queries, qrels, texts):
    """Recompute BM25 variants + dense from scratch (cached doc embeddings)."""
    out = {"runs": {}, "scores": {}, "stage_ms_per_query": {},
           "index_s": {}, "query_tokens": {}}
    tokenizers = {"raw": raw_tokenize,
                  "rishe": RisheTokenizer(lemmatize=False),
                  "rishe_lemma": RisheTokenizer(lemmatize=True)}
    assert tokenizers["rishe"].available, "rishe required"
    out["rishe_version"] = tokenizers["rishe"].version
    for name, tok in tokenizers.items():
        t0 = time.perf_counter()
        doc_tokens = [tok(t) for t in texts]
        q_tokens = {q: tok(t) for q, t in queries.items()}
        bm = BM25(doc_tokens)
        out["index_s"][f"bm25_{name}"] = round(time.perf_counter() - t0, 2)
        out["query_tokens"][name] = q_tokens
        run, scores = {}, {}
        t0 = time.perf_counter()
        for qid in queries:
            hits = bm.search(q_tokens[qid], top_k=100)
            run[qid] = [docs[i]["docid"] for i, _ in hits]
            scores[qid] = hits
        out["stage_ms_per_query"][f"bm25_{name}"] = round(
            (time.perf_counter() - t0) / len(queries) * 1000, 2)
        out["runs"][f"bm25_{name}"] = run
        out["scores"][f"bm25_{name}"] = scores
        print(f"bm25_{name}: index {out['index_s'][f'bm25_{name}']}s, "
              f"search {out['stage_ms_per_query'][f'bm25_{name}']} ms/q", flush=True)

    # Dense: fingerprint-check the cache first; abort rather than re-index.
    meta = json.loads((CACHE / "intfloat_multilingual-e5-small-docs.meta.json")
                      .read_text(encoding="utf-8"))
    fp = fingerprint(DENSE_MODEL, texts, "passage: ")
    assert fp == meta["fingerprint"], "doc-embedding cache fingerprint mismatch"
    dense = DenseRetriever(cache_dir=CACHE)
    dense.index(texts)
    assert dense.from_cache, "expected cached doc embeddings"
    out["dense_model_load_s"] = round(dense.model_load_s, 2)
    dense.search(next(iter(queries.values())), 10)  # warmup, untimed
    run, scores = {}, {}
    t0 = time.perf_counter()
    for qid, qtext in queries.items():
        hits = dense.search(qtext, top_k=100)
        run[qid] = [docs[i]["docid"] for i, _ in hits]
        scores[qid] = hits
    out["stage_ms_per_query"]["dense_e5"] = round(
        (time.perf_counter() - t0) / len(queries) * 1000, 2)
    out["runs"]["dense_e5"] = run
    out["scores"]["dense_e5"] = scores
    print(f"dense_e5: from_cache=True search "
          f"{out['stage_ms_per_query']['dense_e5']} ms/q", flush=True)
    return out


def rerank_dense(docs, queries, texts, dense_scores):
    """Rerank dense top-50, checkpointed. Returns (run, rerank_ms_per_query)."""
    prog = {"run": {}, "rerank_s": 0.0}
    if PROGRESS.exists():
        prog = json.loads(PROGRESS.read_text(encoding="utf-8"))
        print(f"rerank resume: {len(prog['run'])}/{len(queries)} cached",
              flush=True)
    if len(prog["run"]) < len(queries):
        reranker = CrossEncoderReranker()
        print(f"reranker loaded in {reranker.model_load_s:.1f}s", flush=True)
        q0 = next(iter(queries.values()))
        reranker.rerank(q0, [(0, 0.0), (1, 0.0)], texts, top_n=2)  # warmup
        for n, (qid, qtext) in enumerate(queries.items(), 1):
            if qid in prog["run"]:
                continue
            cand = [(int(i), float(s)) for i, s in dense_scores[qid]]
            t0 = time.perf_counter()
            hits = reranker.rerank(qtext, cand, texts, top_n=50)
            prog["rerank_s"] += time.perf_counter() - t0
            prog["run"][qid] = [docs[i]["docid"] for i, _ in hits]
            if n % 25 == 0 or n == len(queries):
                PROGRESS.write_text(json.dumps(prog), encoding="utf-8")
                done = len(prog["run"])
                print(f"  rerank {done}/{len(queries)} "
                      f"({prog['rerank_s'] / done:.2f} s/q so far)", flush=True)
        PROGRESS.write_text(json.dumps(prog), encoding="utf-8")
    ms = round(prog["rerank_s"] / len(queries) * 1000, 2)
    return prog["run"], ms


def query_features(qtext, raw_toks, rishe_toks, lemma_toks):
    changed = (sum(1 for a, b in zip(rishe_toks, lemma_toks) if a != b)
               / max(len(rishe_toks), 1))
    return {
        "len_raw_tokens": len(raw_toks),
        "has_digit": bool(re.search(r"[0-9۰-۹٠-٩]", qtext)),
        "has_latin": bool(re.search(r"[A-Za-z]", qtext)),
        "has_zwnj": "\u200c" in qtext,
        "has_arabic_variant": bool(re.search(r"[يكةؤإأ]", qtext)),
        "has_quote": bool(re.search(r"[«»\"]", qtext)),
        "has_colloquial_marker": bool(COLLOQUIAL & set(raw_toks)),
        "lemma_change_frac": round(changed, 3),
    }


def bucket_stats(qids, feats, pq, key_fn, labels):
    rows = []
    for lab in labels:
        sel = [i for i, q in enumerate(qids) if key_fn(feats[q]) == lab]
        if not sel:
            rows.append({"bucket": lab, "n": 0})
            continue
        rows.append({
            "bucket": lab, "n": len(sel),
            "bm25_raw": float(pq["bm25_raw"][sel].mean()),
            "bm25_rishe_lemma": float(pq["bm25_rishe_lemma"][sel].mean()),
            "lemma_minus_raw": float(
                (pq["bm25_rishe_lemma"][sel] - pq["bm25_raw"][sel]).mean()),
            "dense_e5": float(pq["dense_e5"][sel].mean()),
            "dense_minus_lemma": float(
                (pq["dense_e5"][sel] - pq["bm25_rishe_lemma"][sel]).mean()),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rerank", action="store_true",
                    help="phase A only (anchors/fusion/error); no rerank")
    args = ap.parse_args()

    docs, queries, qrels = load()
    texts = [(d.get("title", "") + " " + d.get("text", "")).strip() for d in docs]
    docid2idx = {d["docid"]: i for i, d in enumerate(docs)}
    qids = [q for q in queries
            if any(g > 0 for g in qrels[q].values())]
    print(f"docs={len(docs)} queries={len(queries)} evaluated={len(qids)}",
          flush=True)
    v01 = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))
    v2prog = json.loads((CACHE / "v2-progress.json").read_text(encoding="utf-8"))

    if RUNS_CACHE.exists():
        comp = json.loads(RUNS_CACHE.read_text(encoding="utf-8"))
        # JSON turns int doc indices in scores into lists; normalize back
        for sysname in comp["scores"]:
            comp["scores"][sysname] = {
                q: [(int(i), float(s)) for i, s in hits]
                for q, hits in comp["scores"][sysname].items()}
        print("reusing cached v0.2 recomputed runs "
              f"(computed {comp.get('computed_at')})", flush=True)
    else:
        comp = compute_runs(docs, queries, qrels, texts)
        comp["computed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        RUNS_CACHE.write_text(json.dumps(comp, ensure_ascii=False), encoding="utf-8")
    runs, scores = comp["runs"], comp["scores"]

    # --- anchors -----------------------------------------------------------
    anchors = {}
    for name in ["bm25_raw", "bm25_rishe", "bm25_rishe_lemma", "dense_e5"]:
        m = evaluate(runs[name], qrels)
        m["ms_per_query"] = comp["stage_ms_per_query"][name]
        anchors[name] = m
    # hybrid (equal RRF) recomputed from fresh bm25-lemma + dense rankings
    hy_run = {q: [docs[i]["docid"] for i, _ in rrf(
        [scores["bm25_rishe_lemma"][q], scores["dense_e5"][q]], weights=[0.5, 0.5])]
        for q in queries}
    anchors["hybrid_rrf_equal_recomputed"] = evaluate(hy_run, qrels)
    # hybrid + hybrid-rerank anchors from cached v2 runs (not recomputed)
    for name in ["hybrid_bm25lemma_dense_rrf", "hybrid_rerank50"]:
        anchors[name + "_cached_v2run"] = evaluate(v2prog["runs"][name], qrels)
    anchors["bm25_rishe_lemma_cached_v2run"] = evaluate(v2prog["bm25_run"], qrels)
    anchors["dense_e5_cached_v2run"] = evaluate(
        v2prog["runs"]["dense_e5"], qrels)

    def run_overlap(a, b, k):
        return float(np.mean([len(set(a[q][:k]) & set(b[q][:k])) / k
                              for q in qids]))
    drift = {
        "dense_vs_cached_top10_overlap": run_overlap(
            runs["dense_e5"], v2prog["runs"]["dense_e5"], 10),
        "dense_vs_cached_top100_overlap": run_overlap(
            runs["dense_e5"], v2prog["runs"]["dense_e5"], 100),
        "dense_identical_top100_frac": float(np.mean(
            [runs["dense_e5"][q] == v2prog["runs"]["dense_e5"][q]
             for q in qids])),
        "bm25lemma_vs_cached_identical_top100_frac": float(np.mean(
            [runs["bm25_rishe_lemma"][q] == v2prog["bm25_run"][q]
             for q in qids])),
        "hybrid_recomputed_vs_cached_identical_top100_frac": float(np.mean(
            [hy_run[q] == v2prog["runs"]["hybrid_bm25lemma_dense_rrf"][q]
             for q in qids])),
    }
    for name, m in anchors.items():
        print(f"anchor {name:42s} nDCG@10={m['nDCG@10']:.4f} "
              f"R@100={m['Recall@100']:.4f} MRR={m['MRR']:.4f}", flush=True)
    print("drift:", {k: round(v, 4) for k, v in drift.items()}, flush=True)

    pq = {name: per_query(runs[name], qrels, qids)["nDCG@10"]
          for name in ["bm25_raw", "bm25_rishe", "bm25_rishe_lemma", "dense_e5"]}

    # --- fusion sweeps -----------------------------------------------------
    sweep_rrf, sweep_score = [], []
    for w in WEIGHTS:
        for kind, fn, table in [
                ("rrf", lambda q, w=w: rrf(
                    [scores["bm25_rishe_lemma"][q], scores["dense_e5"][q]],
                    weights=[1 - w, w]), sweep_rrf),
                ("score", lambda q, w=w: score_fusion(
                    scores["bm25_rishe_lemma"][q], scores["dense_e5"][q], w),
                 sweep_score)]:
            run = {q: [docs[i]["docid"] for i, _ in fn(q)] for q in queries}
            m = evaluate(run, qrels)
            boot = bootstrap_diff(per_query(run, qrels, qids)["nDCG@10"],
                                  pq["dense_e5"])
            table.append({"w_dense": w, **m, "bootstrap_vs_dense": boot})
            print(f"{kind} w_dense={w:.2f} nDCG@10={m['nDCG@10']:.4f} "
                  f"R@100={m['Recall@100']:.4f} MRR={m['MRR']:.4f} "
                  f"diff_vs_dense={boot['mean_diff']:+.4f} "
                  f"CI[{boot['ci95'][0]:+.4f},{boot['ci95'][1]:+.4f}] "
                  f"p={boot['p_two_sided']:.3f}", flush=True)
    best_rrf = max(sweep_rrf, key=lambda r: r["nDCG@10"])
    best_score = max(sweep_score, key=lambda r: r["nDCG@10"])

    # Robustness: is the score-fusion gain a normalization/grid artifact?
    robustness = {"score_fusion_norm_variants": [], "score_fusion_fine_grid": [],
                  "rrf_k_sensitivity": []}
    for kind in ["minmax", "max", "zscore"]:
        for w in [0.70, 0.75, 0.80, 0.85]:
            run = {q: [docs[i]["docid"] for i, _ in score_fusion(
                scores["bm25_rishe_lemma"][q], scores["dense_e5"][q], w,
                norm=kind)] for q in queries}
            m = evaluate(run, qrels)
            robustness["score_fusion_norm_variants"].append(
                {"norm": kind, "w_dense": w, **m,
                 "bootstrap_vs_dense": bootstrap_diff(
                     per_query(run, qrels, qids)["nDCG@10"], pq["dense_e5"])})
    for w in [0.675, 0.70, 0.725, 0.75, 0.775, 0.80, 0.825, 0.85]:
        run = {q: [docs[i]["docid"] for i, _ in score_fusion(
            scores["bm25_rishe_lemma"][q], scores["dense_e5"][q], w)]
            for q in queries}
        robustness["score_fusion_fine_grid"].append(
            {"w_dense": w, **evaluate(run, qrels)})
    for k_rrf in [10, 30, 60, 100]:
        for w in [0.70, 0.80, 0.90]:
            run = {q: [docs[i]["docid"] for i, _ in rrf(
                [scores["bm25_rishe_lemma"][q], scores["dense_e5"][q]],
                weights=[1 - w, w], k=k_rrf)] for q in queries}
            robustness["rrf_k_sensitivity"].append(
                {"k": k_rrf, "w_dense": w, **evaluate(run, qrels),
                 "bootstrap_vs_dense": bootstrap_diff(
                     per_query(run, qrels, qids)["nDCG@10"], pq["dense_e5"])})
    for r in robustness["score_fusion_norm_variants"]:
        print(f"robust score[{r['norm']}] w={r['w_dense']:.2f} "
              f"nDCG@10={r['nDCG@10']:.4f} "
              f"diff={r['bootstrap_vs_dense']['mean_diff']:+.4f} "
              f"p={r['bootstrap_vs_dense']['p_two_sided']:.3f}", flush=True)

    # --- rerank dense-only top-50 ------------------------------------------
    rerank_block = None
    if not args.skip_rerank:
        rr_run, rr_ms = rerank_dense(docs, queries, texts, scores["dense_e5"])
        m = evaluate(rr_run, qrels)
        boot = bootstrap_diff(per_query(rr_run, qrels, qids)["nDCG@10"],
                              pq["dense_e5"])
        hy_rr = v2prog["runs"]["hybrid_rerank50"]
        boot_hy = bootstrap_diff(per_query(hy_rr, qrels, qids)["nDCG@10"],
                                 pq["dense_e5"])
        boot_vs_hy = bootstrap_diff(per_query(rr_run, qrels, qids)["nDCG@10"],
                                    per_query(hy_rr, qrels, qids)["nDCG@10"])
        dense_ms = comp["stage_ms_per_query"]["dense_e5"]
        rerank_block = {
            "dense_rerank50": {**m, "rerank_stage_ms_per_query": rr_ms,
                               "total_ms_per_query": round(dense_ms + rr_ms, 2),
                               "bootstrap_vs_dense": boot},
            "hybrid_rerank50_cached_v2run": {
                **anchors["hybrid_rerank50_cached_v2run"],
                "v2_total_ms_per_query": v01["v2"]["results"]
                ["hybrid_rerank50"]["ms_per_query"],
                "v2_rerank_stage_ms_per_query": v01["v2"]
                ["stage_ms_per_query"]["rerank"],
                "bootstrap_vs_dense": boot_hy},
            "dense_rerank50_vs_hybrid_rerank50_bootstrap": boot_vs_hy,
            "dense_ms_per_query_this_session": dense_ms,
            "config": "same cross-encoder, qint8 ONNX, batch_size=8, "
                      "256-token truncation, reorders top-50 only "
                      "(Recall@100 = dense Recall@100 by construction)",
        }
        print(f"dense_rerank50 nDCG@10={m['nDCG@10']:.4f} "
              f"R@100={m['Recall@100']:.4f} MRR={m['MRR']:.4f} "
              f"rerank {rr_ms} ms/q total {dense_ms + rr_ms:.0f} ms/q "
              f"diff_vs_dense={boot['mean_diff']:+.4f} p={boot['p_two_sided']:.3f}",
              flush=True)

    # --- error analysis ------------------------------------------------------
    feats = {q: query_features(queries[q], comp["query_tokens"]["raw"][q],
                               comp["query_tokens"]["rishe"][q],
                               comp["query_tokens"]["rishe_lemma"][q])
             for q in qids}
    lemma_diff = pq["bm25_rishe_lemma"] - pq["bm25_raw"]
    dense_diff = pq["dense_e5"] - pq["bm25_rishe_lemma"]
    error = {
        "lemma_vs_raw": {
            "bootstrap": bootstrap_diff(pq["bm25_rishe_lemma"], pq["bm25_raw"]),
            "wins_gt_0.01": int((lemma_diff > 0.01).sum()),
            "losses_lt_-0.01": int((lemma_diff < -0.01).sum()),
            "ties_within_0.01": int((np.abs(lemma_diff) <= 0.01).sum()),
            "wins_gt_0.05": int((lemma_diff > 0.05).sum()),
            "losses_lt_-0.05": int((lemma_diff < -0.05).sum()),
        },
        "dense_vs_lemma": {
            "bootstrap": bootstrap_diff(pq["dense_e5"], pq["bm25_rishe_lemma"]),
            "dense_ndcg0": int((pq["dense_e5"] == 0).sum()),
            "lemma_ndcg0": int((pq["bm25_rishe_lemma"] == 0).sum()),
            "raw_ndcg0": int((pq["bm25_raw"] == 0).sum()),
            "dense_lt_lemma": int((dense_diff < -0.01).sum()),
            "dense_gt_lemma": int((dense_diff > 0.01).sum()),
            "dense_ndcg_lt_0.3": int((pq["dense_e5"] < 0.3).sum()),
        },
        "by_length": bucket_stats(
            qids, feats, pq,
            lambda f: ("<=3" if f["len_raw_tokens"] <= 3 else
                       "4-6" if f["len_raw_tokens"] <= 6 else
                       "7-10" if f["len_raw_tokens"] <= 10 else ">10"),
            ["<=3", "4-6", "7-10", ">10"]),
        "by_lemma_change": bucket_stats(
            qids, feats, pq,
            lambda f: ("0" if f["lemma_change_frac"] == 0 else
                       "<=0.34" if f["lemma_change_frac"] <= 0.34 else
                       "<=0.67" if f["lemma_change_frac"] <= 0.67 else ">0.67"),
            ["0", "<=0.34", "<=0.67", ">0.67"]),
    }
    # lemmatization isolated (lemma vs Rishe tokenization only)
    lr = pq["bm25_rishe_lemma"] - pq["bm25_rishe"]
    error["lemma_vs_rishe"] = {
        "bootstrap": bootstrap_diff(pq["bm25_rishe_lemma"], pq["bm25_rishe"]),
        "wins_gt_0.01": int((lr > 0.01).sum()),
        "losses_lt_-0.01": int((lr < -0.01).sum()),
        "ties_within_0.01": int((np.abs(lr) <= 0.01).sum()),
    }
    lens = [feats[q]["len_raw_tokens"] for q in qids]
    error["query_length"] = {"min": min(lens), "median": float(np.median(lens)),
                             "mean": float(np.mean(lens)), "max": max(lens)}
    # failure granularity: nDCG@10=0 but relevant doc still in top-100?
    id2doc = {d["docid"]: d for d in docs}
    error["zero_ndcg_granularity"] = {}
    for name in ["bm25_raw", "bm25_rishe_lemma", "dense_e5"]:
        zero = [q for q in qids
                if ndcg_at_k(runs[name][q], qrels[q]) == 0]
        rec = [recall_at_k(runs[name][q], qrels[q]) for q in zero]
        error["zero_ndcg_granularity"][name] = {
            "n_zero": len(zero),
            "of_zero_recall100_gt_0": int(sum(1 for r in rec if r > 0)),
            "mean_recall100_of_zero": float(np.mean(rec)) if rec else None,
            "top1_title_matches_relevant_title": int(sum(
                1 for q in zero
                if id2doc[runs[name][q][0]].get("title") in
                {id2doc[d].get("title") for d, g in qrels[q].items() if g > 0})),
        }
    for feat in ["has_digit", "has_latin", "has_zwnj", "has_arabic_variant",
                 "has_quote", "has_colloquial_marker"]:
        error[f"by_{feat}"] = bucket_stats(
            qids, feats, pq, lambda f, k=feat: str(f[k]), ["True", "False"])

    def examples(order, n=6):
        out = []
        for i in order[:n]:
            q = qids[i]
            out.append({
                "qid": q, "query": queries[q], "features": feats[q],
                "n_relevant": int(sum(1 for g in qrels[q].values() if g > 0)),
                "ndcg": {k: round(float(pq[k][i]), 4) for k in pq},
                "lemma_minus_raw": round(float(lemma_diff[i]), 4),
                "dense_top1_title": docs[docid2idx[runs["dense_e5"][q][0]]]
                .get("title", ""),
                "lemma_top1_title": docs[docid2idx[
                    runs["bm25_rishe_lemma"][q][0]]].get("title", ""),
            })
        return out
    error["examples_lemma_helps"] = examples(
        list(np.argsort(-lemma_diff)))
    error["examples_lemma_hurts"] = examples(list(np.argsort(lemma_diff)))
    dense_fail = [i for i in np.argsort(-pq["bm25_rishe_lemma"])
                  if pq["dense_e5"][i] == 0]
    error["examples_dense_zero_lemma_good"] = examples(dense_fail)
    lemma_fail = [i for i in np.argsort(-pq["dense_e5"])
                  if pq["bm25_rishe_lemma"][i] == 0]
    error["examples_lemma_zero_dense_good"] = examples(lemma_fail)

    # --- write outputs -------------------------------------------------------
    result = {
        "version": "v0.2 experiments (local, unpublished)",
        "date": time.strftime("%Y-%m-%d"),
        "subset": v01["manifest"], "queries_evaluated": len(qids),
        "rishe_version": comp["rishe_version"],
        "dense_model": DENSE_MODEL, "rerank_model": RERANK_MODEL,
        "inference": "ONNX Runtime CPU, qint8 AVX512-VNNI exports, "
                     "256-token truncation",
        "cpu_count": os.cpu_count(),
        "runs_recomputed_at": comp.get("computed_at"),
        "stage_ms_per_query_this_session": comp["stage_ms_per_query"],
        "index_s_this_session": comp["index_s"],
        "anchors": anchors, "anchor_drift_vs_v0.1": drift,
        "weighted_rrf_sweep": sweep_rrf,
        "weighted_score_fusion_sweep": sweep_score,
        "best_weighted_rrf": best_rrf, "best_score_fusion": best_score,
        "fusion_robustness": robustness,
        "rerank": rerank_block,
        "error_analysis": error,
        "notes": [
            "Pooled subset, NOT full-corpus MIRACL; inflated, not "
            "leaderboard-comparable; between-system comparison only.",
            "Fusion candidate pool = union of BM25-lemma top-100 and dense "
            "top-100, output top-100 (same as v2 RRF).",
            "Bootstrap: paired per-query nDCG@10, 10000 resamples, seed 42. "
            "Best-weight CIs are post-hoc (weight selected on the same dev "
            "queries) and uncorrected for sweep selection.",
            "Latency sequential single-query wall time after warmup on a "
            "shared CPU; indicative, not a serving benchmark. Rerank scores "
            "under qint8 are batch-size sensitive, so batch_size=8 matches v2.",
        ],
    }
    (ROOT / "results/results-v0.2.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    def fmt(m):
        return (f"{m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR']:.4f}")
    L = ["# Results v0.2 — weighted fusion, dense rerank, error analysis",
         "",
         f"Pooled MIRACL-fa dev subset (same as v0.1): {len(docs)} docs, "
         f"{len(qids)} queries, Rishe {comp['rishe_version']}, "
         f"`{DENSE_MODEL}` + `{RERANK_MODEL}` (qint8 ONNX CPU). "
         f"Run {result['date']}. Local/unpublished; v0.1 files untouched.",
         "",
         "## Anchor reproduction", "",
         "| System | nDCG@10 | Recall@100 | MRR | ms/query (this session) |",
         "|---|---|---|---|---|"]
    for name in ["bm25_raw", "bm25_rishe", "bm25_rishe_lemma", "dense_e5"]:
        L.append(f"| {name} (recomputed) | {fmt(anchors[name])} | "
                 f"{anchors[name]['ms_per_query']} |")
    L.append(f"| hybrid RRF equal-weight (recomputed) | "
             f"{fmt(anchors['hybrid_rrf_equal_recomputed'])} | — |")
    L.append(f"| hybrid_rerank50 (cached v2 run, re-evaluated) | "
             f"{fmt(anchors['hybrid_rerank50_cached_v2run'])} | "
             f"{v01['v2']['results']['hybrid_rerank50']['ms_per_query']} (v2) |")
    L += ["",
          f"Drift vs v0.1: dense top-100 identical for "
          f"{drift['dense_identical_top100_frac']:.1%} of queries "
          f"(mean top-10 overlap {drift['dense_vs_cached_top10_overlap']:.3f}); "
          f"BM25-lemma identical top-100 for "
          f"{drift['bm25lemma_vs_cached_identical_top100_frac']:.1%}; "
          f"recomputed equal-RRF hybrid identical for "
          f"{drift['hybrid_recomputed_vs_cached_identical_top100_frac']:.1%}.",
          "",
          "## Weighted RRF sweep (BM25-lemma + dense)", "",
          "score = (1-w)/(60+rank_bm25) + w/(60+rank_dense); candidate pool "
          "= union of both top-100s. Bootstrap = paired per-query nDCG@10 "
          "diff vs dense alone (10k resamples, seed 42).", "",
          "| w_dense | nDCG@10 | Recall@100 | MRR | ΔnDCG vs dense | 95% CI | p |",
          "|---|---|---|---|---|---|---|"]
    for r in sweep_rrf:
        b = r["bootstrap_vs_dense"]
        L.append(f"| {r['w_dense']:.2f} | {fmt(r)} | {b['mean_diff']:+.4f} | "
                 f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | "
                 f"{b['p_two_sided']:.3f} |")
    L.append(f"| 1.00 (dense alone) | {fmt(anchors['dense_e5'])} | — | — | — |")
    L += ["", "## Weighted score fusion (secondary check)", "",
          "Min-max-normalized top-100 scores per system, missing doc = 0, "
          "weighted sum.", "",
          "| w_dense | nDCG@10 | Recall@100 | MRR | ΔnDCG vs dense | 95% CI | p |",
          "|---|---|---|---|---|---|---|"]
    for r in sweep_score:
        b = r["bootstrap_vs_dense"]
        L.append(f"| {r['w_dense']:.2f} | {fmt(r)} | {b['mean_diff']:+.4f} | "
                 f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | "
                 f"{b['p_two_sided']:.3f} |")
    L += ["", "## Fusion robustness", "",
          "Score-fusion gain by normalization (bootstrap vs dense):", "",
          "| norm | w_dense | nDCG@10 | Recall@100 | MRR | ΔnDCG | p |",
          "|---|---|---|---|---|---|---|"]
    for r in robustness["score_fusion_norm_variants"]:
        L.append(f"| {r['norm']} | {r['w_dense']:.2f} | {fmt(r)} | "
                 f"{r['bootstrap_vs_dense']['mean_diff']:+.4f} | "
                 f"{r['bootstrap_vs_dense']['p_two_sided']:.3f} |")
    L += ["", "Min-max score fusion, fine grid: " + ", ".join(
        f"w={r['w_dense']:.3f}: {r['nDCG@10']:.4f}"
        for r in robustness["score_fusion_fine_grid"]) + ".",
        "", "Weighted RRF by k: " + ", ".join(
        f"k={r['k']},w={r['w_dense']:.2f}: {r['nDCG@10']:.4f}"
        for r in robustness["rrf_k_sensitivity"]) + ".", ""]
    if rerank_block:
        dr = rerank_block["dense_rerank50"]
        hr = rerank_block["hybrid_rerank50_cached_v2run"]
        L += ["", "## Rerank dense-only top-50 vs hybrid top-50", "",
              "| System | nDCG@10 | Recall@100 | MRR | total ms/query | "
              "ΔnDCG vs dense (95% CI, p) |", "|---|---|---|---|---|---|",
              f"| dense_e5 | {fmt(anchors['dense_e5'])} | "
              f"{anchors['dense_e5']['ms_per_query']} | — |",
              f"| dense_rerank50 | {fmt(dr)} | {dr['total_ms_per_query']} | "
              f"{dr['bootstrap_vs_dense']['mean_diff']:+.4f} "
              f"[{dr['bootstrap_vs_dense']['ci95'][0]:+.4f}, "
              f"{dr['bootstrap_vs_dense']['ci95'][1]:+.4f}], "
              f"p={dr['bootstrap_vs_dense']['p_two_sided']:.3f} |",
              f"| hybrid_rerank50 (v2 cached run) | {fmt(hr)} | "
              f"{hr['v2_total_ms_per_query']} (v2 session) | "
              f"{hr['bootstrap_vs_dense']['mean_diff']:+.4f} "
              f"[{hr['bootstrap_vs_dense']['ci95'][0]:+.4f}, "
              f"{hr['bootstrap_vs_dense']['ci95'][1]:+.4f}], "
              f"p={hr['bootstrap_vs_dense']['p_two_sided']:.3f} |",
              "",
              f"Rerank stage this session: {dr['rerank_stage_ms_per_query']} "
              f"ms/query (v2 session: {hr['v2_rerank_stage_ms_per_query']} "
              "ms/query; shared-CPU load differs, latency indicative only). "
              "Reranking reorders top-50 only, so Recall@100 is unchanged "
              "by construction."]
    # error analysis tables
    lv, dv = error["lemma_vs_raw"], error["dense_vs_lemma"]
    L += ["", "## Per-query error analysis", "",
          f"Lemma vs raw BM25: mean ΔnDCG@10 "
          f"{lv['bootstrap']['mean_diff']:+.4f} "
          f"[{lv['bootstrap']['ci95'][0]:+.4f}, {lv['bootstrap']['ci95'][1]:+.4f}], "
          f"p={lv['bootstrap']['p_two_sided']:.3f}; wins>0.01: {lv['wins_gt_0.01']}, "
          f"losses<-0.01: {lv['losses_lt_-0.01']}, ties: {lv['ties_within_0.01']} "
          f"(of {len(qids)}).",
          f"Lemmatization alone (lemma vs Rishe tokenization): mean Δ "
          f"{error['lemma_vs_rishe']['bootstrap']['mean_diff']:+.4f} "
          f"[{error['lemma_vs_rishe']['bootstrap']['ci95'][0]:+.4f}, "
          f"{error['lemma_vs_rishe']['bootstrap']['ci95'][1]:+.4f}]; "
          f"wins {error['lemma_vs_rishe']['wins_gt_0.01']}, losses "
          f"{error['lemma_vs_rishe']['losses_lt_-0.01']}, ties "
          f"{error['lemma_vs_rishe']['ties_within_0.01']}. "
          f"Query length (raw tokens): min {error['query_length']['min']}, "
          f"median {error['query_length']['median']:.0f}, "
          f"max {error['query_length']['max']}.",
          f"Dense vs BM25-lemma: mean Δ {dv['bootstrap']['mean_diff']:+.4f}; "
          f"nDCG@10=0 queries — raw {dv['raw_ndcg0']}, lemma {dv['lemma_ndcg0']}, "
          f"dense {dv['dense_ndcg0']}; dense worse than lemma by >0.01 on "
          f"{dv['dense_lt_lemma']} queries, better on {dv['dense_gt_lemma']}.",
          ""]
    for title, key in [("By query length (raw tokens)", "by_length"),
                       ("By fraction of query tokens changed by lemmatizer",
                        "by_lemma_change"),
                       ("Contains digit", "by_has_digit"),
                       ("Contains Latin letters", "by_has_latin"),
                       ("Contains ZWNJ", "by_has_zwnj"),
                       ("Contains Arabic-script variants (ي ك ة ؤ إ أ)",
                        "by_has_arabic_variant"),
                       ("Contains quotes", "by_has_quote"),
                       ("Contains colloquial marker", "by_has_colloquial_marker")]:
        L += [f"### {title}", "",
              "| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |",
              "|---|---|---|---|---|---|---|"]
        for r in error[key]:
            if r["n"] == 0:
                L.append(f"| {r['bucket']} | 0 | — | — | — | — | — |")
            else:
                L.append(f"| {r['bucket']} | {r['n']} | {r['bm25_raw']:.4f} | "
                         f"{r['bm25_rishe_lemma']:.4f} | "
                         f"{r['lemma_minus_raw']:+.4f} | {r['dense_e5']:.4f} | "
                         f"{r['dense_minus_lemma']:+.4f} |")
        L.append("")
    for title, key in [("Lemma helps most", "examples_lemma_helps"),
                       ("Lemma hurts most", "examples_lemma_hurts"),
                       ("Dense nDCG=0, lemma good",
                        "examples_dense_zero_lemma_good"),
                       ("Lemma nDCG=0, dense good",
                        "examples_lemma_zero_dense_good")]:
        L += [f"### Examples: {title}", ""]
        for e in error[key]:
            L.append(f"- `{e['qid']}` {e['query']} — raw "
                     f"{e['ndcg']['bm25_raw']:.3f}, lemma "
                     f"{e['ndcg']['bm25_rishe_lemma']:.3f}, dense "
                     f"{e['ndcg']['dense_e5']:.3f} "
                     f"(relevant docs: {e['n_relevant']})")
        L.append("")
    L += ["## Limits", "",
          "> Pooled subset, NOT full-corpus MIRACL: metrics inflated and not "
          "leaderboard-comparable; only between-system comparison on this "
          "subset is valid. Quantized qint8 ONNX inference, 256-token "
          "truncation. Latency on a shared CPU, indicative only. "
          "Best fusion weight is selected on the same dev queries it is "
          "evaluated on (post-hoc); its bootstrap CI does not correct for "
          "sweep selection. Feature buckets are computable proxies "
          "(e.g. Latin letters / quotes for entity-like queries), not gold "
          "annotations.", ""]
    (ROOT / "results/RESULTS-v0.2.md").write_text("\n".join(L) + "\n",
                                                  encoding="utf-8")
    print("wrote results/RESULTS-v0.2.md and results/results-v0.2.json",
          flush=True)


if __name__ == "__main__":
    main()
