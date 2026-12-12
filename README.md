# Persian RAG Benchmark

How much does Persian-aware text processing actually help retrieval?
This project measures it — honestly, on real MIRACL-fa judgments.

**Headlines (actual runs, pooled subset — see limits):**
- v1 lexical: BM25 with Rishe normalization + tokenization +
  lemmatization reaches **nDCG@10 0.5928** vs **0.5399** for raw
  whitespace BM25 (+0.053), Recall@100 0.9551 vs 0.9247.
- v2 dense: `multilingual-e5-small` alone reaches **nDCG@10 0.7311**,
  Recall@100 0.9949. BM25-lemma+dense RRF hybrid *hurts* nDCG
  (0.6989) while raising Recall@100 to 0.9984; cross-encoder
  reranking the hybrid top-50 recovers to **0.7397** — best, but only
  +0.009 over dense alone at ~54x the query latency on this CPU.
All on 632 MIRACL-fa dev queries over an 11,405-doc pooled subset.

Full table: [results/RESULTS.md](results/RESULTS.md) ·
Machine-readable: [results/results.json](results/results.json)

## What is real, what is not

Real:
- MIRACL-fa **dev** topics + qrels (632 queries), all 6,405 judged docs,
  plus 5,000 reservoir-sampled distractors (seed 42) streamed from the
  full 2,207,172-doc fa corpus. Source: `miracl/miracl` +
  `miracl/miracl-corpus` on Hugging Face (apache-2.0).
- Rishe 1.1.5 (`pip install rishe`) normalization/tokenization/lemmatization.
- BM25, TF-IDF cosine, RRF hybrid — pure-Python implementations in
  `persian_rag/`, metrics nDCG@10 / Recall@100 / MRR in `metrics.py`.
- v2 dense + rerank (`persian_rag/dense.py`): e5-small bi-encoder
  (384d, exact cosine, embeddings cached in `data/cache/`) and
  mMARCO-mMiniLM cross-encoder reranking hybrid top-50, both via
  ONNX Runtime CPU using the models' published qint8 AVX512-VNNI
  exports (quantized inference, disclosed — may differ slightly
  from fp32). Doc indexing took 421.5s first run on this shared
  4-core CPU; rerank latency ~3.0s/query sequential.
- Citation agent (`agent.py`): extractive answers, every sentence cited
  `[docid]`, no LLM — so it cannot hallucinate, and also cannot synthesize.

Not real / not claimed:
- **Not full-corpus MIRACL.** Pooled-subset numbers are inflated versus
  searching 2.2M docs and are **not leaderboard-comparable**. The
  comparison *between systems on the same subset* is the valid claim.
- **TF-IDF (v1) is not dense retrieval** — it is sparse lexical.
  Dense numbers are v2 only, from the quantized ONNX exports above,
  with doc/pair text truncated at 256 tokens.
- **Latency is indicative, not a serving benchmark**: shared/
  throttled CPU (BM25 stage measured 53.8 ms/query in the v2 run
  vs 13.8 in v1).
- **No LLM generation, no LangGraph runtime yet.** The agent is written
  as LangGraph-shaped nodes (retrieve → grade → rewrite → compose) over a
  state dict, ready to port; the compose node is extractive in v1.

## Architecture

```
query ─► tokenizer ─► retriever ─► ranked docs ─► citation agent ─► cited answer
         raw | Rishe    BM25 | TF-IDF | RRF        retrieve → grade_evidence
         Rishe+lemma    dense e5 | hybrid RRF      ↺ rewrite_query (if weak)
                        └─► cross-encoder rerank top-50
                                                   compose (extractive, [docid])
```

- `persian_rag/tokenize.py` — raw baseline vs Rishe (with labelled fallback)
- `persian_rag/retrievers.py` — BM25 (k1=1.5, b=0.75), TF-IDF, RRF (k=60)
- `persian_rag/metrics.py` — graded nDCG@10, Recall@100, MRR
- `persian_rag/agent.py` — citation agent + graph outline
- `scripts/download_miracl_fa_subset.py` — reproducible subset build
- `scripts/run_benchmark.py` — v1 lexical variants, writes results/
- `persian_rag/dense.py` + `scripts/run_benchmark_v2.py` — v2 dense/hybrid/rerank, merges into results/

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_miracl_fa_subset.py   # streams ~270 MB, keeps 11,405 docs
.venv/bin/python scripts/run_benchmark.py               # v1, ~1 min
.venv/bin/pip install -r requirements-v2.txt            # ONNX Runtime etc.
.venv/bin/python scripts/run_benchmark_v2.py            # v2; first run indexes
                                                        # docs (~7 min here) +
                                                        # reranks 632 queries;
                                                        # embeddings/progress cached
.venv/bin/python -m unittest discover -s tests          # 11 tests
```

## Findings so far

1. **Lemmatization is the big win** (+0.036 nDCG@10 over Rishe
   tokenization alone): Persian morphology means surface forms miss.
2. Normalization+tokenization alone: +0.017 over raw.
3. TF-IDF < BM25 here; lexical RRF hybrid ≈ BM25-Rishe, no gain.
4. Dense e5-small dominates lexical (+0.138 nDCG@10 over BM25-lemma).
   Adding BM25-lemma via unweighted RRF *dilutes* it (−0.032 nDCG,
   +0.004 Recall@100) — equal-weight fusion is not free.
5. Cross-encoder rerank of hybrid top-50 is best overall (0.7397)
   but the margin over dense alone (+0.009) costs ~3s/query on this
   CPU. Dense-only is the sensible default; rerank where latency
   budget allows, and try weighted fusion / reranking dense top-50.

## Roadmap (v3)

- Weighted RRF / score fusion; rerank dense-only top-50; larger e5
- Full-corpus run (2.2M docs) with an inverted-index engine (e.g. Pyserini/BM25S)
- LLM compose node in LangGraph with citation-faithfulness eval
- HF Space demo; error analysis per query type
