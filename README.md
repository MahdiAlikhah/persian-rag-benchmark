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
- v0.2 fusion: min-max **score fusion** (w_dense=0.75–0.80) of
  BM25+Rishe-lemma and e5-small reaches **nDCG@10 0.7430** — above
  dense alone and above hybrid+rerank, at ~66ms/query instead of
  ~3.1s. Weighted RRF never beats dense (negative result, kept).
All on 632 MIRACL-fa dev queries over an 11,405-doc pooled subset.

Full table: [results/RESULTS.md](results/RESULTS.md) ·
Machine-readable: [results/results.json](results/results.json) ·
v0.2: [results/RESULTS-v0.2.md](results/RESULTS-v0.2.md) ·
[results/results-v0.2.json](results/results-v0.2.json)
(published record — reruns write separate `results/v1-results.json` /
`results/v2-results.json` with per-query runs saved)

Significance (paired bootstrap on saved runs, n=632): Rishe+lemma vs
raw ΔnDCG@10 +0.056 [0.041, 0.072], lemma vs Rishe-only +0.036
[0.022, 0.050] — both established. Lexical RRF hybrid vs BM25-Rishe
Δ −0.006 [−0.013, +0.001] — no gain. v2 rerun (v2-results.json):
rerank-hybrid vs dense-only Δ +0.007 [−0.013, +0.028] — **not
significant** (the +0.009 headline was noise); rerank vs unranked
hybrid +0.042 [0.019, 0.065] and hybrid dilution −0.035 [−0.055, −0.016]
are both established. v0.2 (results/results-v0.2.json): score fusion
vs dense Δ +0.012 [+0.002, +0.022], p≈0.018 — established, but the
weight was selected on the same dev queries (post-hoc). Dense+rerank
vs dense Δ −0.0003, p=0.98 — the reranker adds nothing on dense's own
ordering; its v0.1 gain was hybrid candidate-pool rescue.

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
- **No LLM generation in this repo.** Retrieval and answer *evaluation*
  are implemented; generation itself is your system's job. The bundled
  faithfulness checker is lexical token support, not entailment.

## Architecture

```
query ─► tokenizer ─► retriever ─► ranked docs
         raw | Rishe    BM25 | TF-IDF | RRF
         Rishe+lemma    dense e5 | hybrid RRF
                        └─► cross-encoder rerank top-50
```

- `persian_rag/tokenize.py` — raw baseline vs Rishe (with labelled fallback)
- `persian_rag/retrievers.py` — BM25 (k1=1.5, b=0.75), TF-IDF, RRF (k=60)
- `persian_rag/metrics.py` — graded nDCG@10, Recall@100, MRR + bootstrap CIs
- `persian_rag/faithfulness.py` — deterministic claim/citation grounding checks
- `scripts/evaluate_run.py` — score external TREC/JSON runs against qrels
- `scripts/evaluate_answers.py` — score generated answers against a corpus
- `scripts/download_miracl_fa_subset.py` — reproducible subset build
- `scripts/run_benchmark.py` — v1 lexical variants, writes `results/v1-results.json` (with per-query runs)
- `persian_rag/dense.py` + `scripts/run_benchmark_v2.py` — v2 dense/hybrid/rerank, writes `results/v2-results.json`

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
.venv/bin/python -m unittest discover -s tests          # 24 tests
```

## Evaluate your own Persian RAG run

You do not need to use this project's retrievers. Export your system's
per-query ranking and score it against a qrels file.

Install from PyPI:

```bash
pip install persian-rag-benchmark
persian-rag-eval YOUR_QRELS.tsv YOUR_RUN.trec BASELINE_RUN.trec
persian-rag-faithfulness answers.jsonl --corpus corpus.jsonl  # see below
```

```bash
python scripts/evaluate_run.py YOUR_QRELS.tsv YOUR_RUN.trec BASELINE_RUN.trec
# or JSON rankings: {"query-id": ["doc-id", ...], ...}
python scripts/evaluate_run.py YOUR_QRELS.tsv YOUR_RUN.json --json > report.json
```

Formats:

- **Qrels** — whitespace-separated, at least four columns:
  `query_id ignore doc_id grade` (grade `> 0` means relevant).
- **TREC run** — `query_id Q0 doc_id rank score run_name`.
- **JSON run** — `{"query-id": ["doc-id", ...]}` in ranked order.

The evaluator reports nDCG@10, Recall@100, and MRR with 95% bootstrap
confidence intervals. With two or more runs it also adds a paired nDCG@10
comparison: mean delta, bootstrap CI, and a sign-flip permutation
p-value. Treat a delta whose CI crosses zero as not established — small
gains on hundreds of queries are often noise.

The bundled MIRACL-fa subset is useful for comparisons on that subset,
but it is pooled and not leaderboard-comparable. For your own system,
prefer qrels covering your actual query distribution and judged pool.

## Evaluate generated answers for faithfulness

Export one or more generated answers as JSONL:

```json
{"query_id": "q1", "answer": "تهران پایتخت ایران است [d1].", "retrieved_docids": ["d1"]}
```

Then score them against your corpus:

```bash
python scripts/evaluate_answers.py answers.jsonl --corpus corpus.jsonl
python scripts/evaluate_answers.py mine.jsonl baseline.jsonl --corpus corpus.jsonl --json > report.json
```

The checker splits answers into sentences/claims, extracts `[docid]`
citations, and measures what fraction of each claim's content tokens
appear in the cited documents (or the retrieved set when uncited).
It reports faithfulness (claims at ≥60% token support), mean token
support, citation coverage, and invalid citations, with bootstrap CIs
and paired comparisons between answer files.

This is a deterministic lexical check, **not** LLM entailment and not a
proof that a sentence is true: numbers, negation, and entity swaps can
pass it. Treat it as a fast grounding smoke test; add a calibrated
judge or human labels where a wrong supported-looking claim is costly.

Calibration (30-claim sample from a 30-question live pilot over the
chatbot FAQ corpus, judged against cited evidence): agreement 0.71,
precision 0.75, recall 0.90 on the 14 non-artifact claims. Errors
cluster as expected — false positives where the model paraphrases
across documents (high token overlap, no entailment), false negatives
on verbatim claims with heavy rewording. Bare `[docid]` lines are not
counted as claims (fixed after calibration exposed them as ~half the
sample). Use the score as a grounding smoke test, not a verdict.

## Findings so far

1. **Lemmatization is the big win** (+0.036 nDCG@10 over Rishe
   tokenization alone): Persian morphology means surface forms miss.
2. Normalization+tokenization alone: +0.017 over raw.
3. TF-IDF < BM25 here; lexical RRF hybrid ≈ BM25-Rishe, no gain.
4. Dense e5-small dominates lexical (+0.138 nDCG@10 over BM25-lemma).
   Adding BM25-lemma via unweighted RRF *dilutes* it (−0.032 nDCG,
   +0.004 Recall@100) — equal-weight fusion is not free.
5. Cross-encoder rerank of hybrid top-50 scores highest numerically
   (0.7397) but its margin over dense alone is **not significant**
   (+0.007, CI crosses zero; rerun in v2-results.json) and costs
   ~3s/query on this CPU. Dense-only is the sensible default; rerank
   where latency budget allows, and try weighted fusion / reranking
   dense top-50.
6. **Score fusion is the cheap win** (v0.2): min-max-normalized
   weighted score fusion (w_dense 0.75–0.80) reaches 0.7430, above
   dense alone (+0.012, CI excludes 0) and hybrid+rerank, at fusion
   latency instead of ~3s/query. The gain is a plateau across weights
   and survives z-score normalization but not max-normalization, so
   the claim must name the normalization. Weighted RRF never beats
   dense (best +0.0002, p=0.93); dense+rerank equals dense (p=0.98).
   Full tables + error analysis: `results/RESULTS-v0.2.md`.

## Roadmap (v3)

- Larger e5; test whether the score-fusion gain survives scale-up
- Full-corpus run (2.2M docs) with an inverted-index engine (e.g. Pyserini/BM25S)
- Calibrate the lexical faithfulness check against human/LLM judgments; LLM compose node
- HF Space demo; error analysis per query type
