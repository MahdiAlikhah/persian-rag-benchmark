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
- v0.3 multi-evidence: nDCG measures finding *a* relevant passage;
  real answers often need several clauses together. On a new
  clause-structured insurance corpus (20 Supreme Insurance Council
  regulations, 314 article passages) with a 30-question evidence
  pilot (24/30 multi-slot), **CER@5** (all required evidence slots
  in top-5) is **0.8000** for BM25+Rishe-lemma, **0.7333** for
  dense e5-small, **0.8000** for score fusion (best
  EvidenceRecall@5, 0.8833) — dense wins on MIRACL ranking but not
  on evidence completeness. Pilot annotations are machine-authored
  and human-reviewed, so these numbers are **provisional**; at
  n=30 the CER gaps are 2 questions and not significant.

Full table: [results/RESULTS.md](results/RESULTS.md) ·
Machine-readable: [results/results.json](results/results.json) ·
v0.2: [results/RESULTS-v0.2.md](results/RESULTS-v0.2.md) ·
[results/results-v0.2.json](results/results-v0.2.json) ·
v0.3: [results/INSURANCE-PILOT-v0.3.md](results/INSURANCE-PILOT-v0.3.md) ·
[docs/V0.3-MULTI-EVIDENCE.md](docs/V0.3-MULTI-EVIDENCE.md)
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
ordering; its v0.1 gain was hybrid candidate-pool rescue. v0.3 pilot
CER differences (n=30) are descriptive only — no significance claimed.

## What is real, what is not

Real:
- MIRACL-fa **dev** topics + qrels (632 queries), all 6,405 judged docs,
  plus 5,000 reservoir-sampled distractors (seed 42) streamed from the
  full 2,207,172-doc fa corpus. Source: `miracl/miracl` +
  `miracl/miracl-corpus` on Hugging Face (apache-2.0).
- Rishe 1.1.5 (`pip install rishe`) normalization/tokenization/lemmatization.
- BM25, TF-IDF cosine, RRF hybrid — pure-Python implementations in
  `persian_rag/`, metrics nDCG@10 / Recall@100 / MRR in `metrics.py`.
- v0.3 multi-evidence metrics (`metrics.py`): slot-based CER@k,
  EvidenceRecall@k, NearComplete@k, PPR@k over annotated evidence
  sets, plus a clause-structured insurance corpus (20 regulations,
  314 article passages; `scripts/download_insurance_corpus.py`) and
  a 30-question evidence pilot
  (`results/evidence-insurance-pilot-v0.3.jsonl`).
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
- **Insurance pilot is provisional.** 30 machine-authored,
  human-reviewed questions over 314 passages (spot-check: 60/64
  slot-doc pairs fully supported); CER numbers are pilot-scale, not
  a leaderboard, and the saved baseline-runs file contains the
  BM25-lemma run — dense/fusion runs regenerate via
  `scripts/run_insurance_pilot.py` with the dense extras installed.
  MIRACL qrels are relevance judgments, not evidence sets, so CER is
  never computed from them.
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
- `persian_rag/metrics.py` — graded nDCG@10, Recall@100, MRR, slot-based
  CER/EvidenceRecall/NearComplete/PPR + bootstrap CIs
- `persian_rag/faithfulness.py` — deterministic claim/citation grounding checks
- `scripts/evaluate_run.py` — score external TREC/JSON runs against qrels
- `scripts/evaluate_evidence.py` — score runs against evidence-slot annotations
- `scripts/evaluate_answers.py` — score generated answers against a corpus
- `scripts/download_miracl_fa_subset.py` — reproducible subset build
- `scripts/download_insurance_corpus.py` + `scripts/run_insurance_pilot.py`
  — v0.3 insurance corpus build and evidence-pilot baselines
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
.venv/bin/python -m unittest discover -s tests          # 40 tests
# v0.3 insurance evidence pilot (dense/fusion need requirements-v2.txt):
.venv/bin/python scripts/download_insurance_corpus.py
.venv/bin/python scripts/run_insurance_pilot.py
.venv/bin/python scripts/evaluate_evidence.py \
    results/evidence-insurance-pilot-v0.3.jsonl \
    results/insurance-baseline-runs-v0.3.json
```

## Evaluate your own Persian RAG run

You do not need to use this project's retrievers. Export your system's
per-query ranking and score it against a qrels file.

Install from PyPI:

```bash
pip install persian-rag-benchmark
persian-rag-eval YOUR_QRELS.tsv YOUR_RUN.trec BASELINE_RUN.trec
persian-rag-evidence evidence.jsonl YOUR_RUN.trec BASELINE_RUN.trec  # see below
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

## Multi-evidence evaluation (v0.4)

nDCG/Recall over qrels measure finding *a* relevant passage. Real RAG
answers often need several pieces together — coverage clause +
exclusion + limit, condition + exception. v0.3 scores that directly
with **evidence slots**: each required fact is a slot, and a slot
lists every docid that can satisfy it (alternatives live inside a
slot, requirements across slots; one doc may satisfy several slots).
Design and annotation schema: [docs/V0.3-MULTI-EVIDENCE.md](docs/V0.3-MULTI-EVIDENCE.md).

- **CER@k** (Complete Evidence Recall) — fraction of queries where
  *all* slots are satisfied in the top-k: "could the generator answer
  fully from this context?"
- **EvidenceRecall@k** — mean fraction of slots satisfied (partial
  credit; never report CER without it).
- **PPR@k** — only the slot flagged primary: the old single-passage
  view, kept so the completeness-vs-primary trade-off stays visible.
- **NearComplete@k** — missing at most one slot (diagnostic).

Score your own run against evidence annotations (JSONL in the pilot
schema, or JSON `{qid: [slots]}`):

```bash
persian-rag-evidence evidence.jsonl YOUR_RUN.trec BASELINE_RUN.trec
python scripts/evaluate_evidence.py evidence.jsonl run.json --ks 5,10 --json
# bundled pilot (saved baseline file holds the BM25-lemma run):
python scripts/evaluate_evidence.py \
    results/evidence-insurance-pilot-v0.3.jsonl \
    results/insurance-baseline-runs-v0.3.json
```

Runs may be TREC or JSON rankings, as with `persian-rag-eval`. The
report gives CER/EvidenceRecall/NearComplete/PPR at each k with 95%
bootstrap CIs, counts queries missing from a run (scored 0), and with
two or more runs adds paired CER/EvidenceRecall comparisons (delta,
bootstrap CI, sign-flip p-value).

Insurance pilot (30 questions, 24 multi-slot, machine-authored +
human-reviewed — provisional): CER@5 / EvidenceRecall@5 / PPR@5 is
0.8000/0.8333/0.8333 for BM25+Rishe-lemma, 0.7333/0.8333/0.8333 for
dense e5-small, 0.8000/0.8833/0.8667 for score fusion; CER@10 is
0.9000/0.8667/0.9000. Dense wins none of the evidence metrics at k=5
despite dominating MIRACL ranking — at n=30 these gaps are 2
questions, so treat them as a pilot signal, not a ranking. Full
review copy: [results/INSURANCE-PILOT-v0.3.md](results/INSURANCE-PILOT-v0.3.md).
A 39-question MIRACL-fa pilot ([results/EVIDENCE-PILOT-v0.3.md](results/EVIDENCE-PILOT-v0.3.md))
documents why Wikipedia QA mostly yields single-slot questions, and
why CER must not be computed from qrels.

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
   where latency budget allows. (Weighted fusion and dense-top-50
   reranking were tested in v0.2 — see finding 6.)
6. **Score fusion is the cheap win** (v0.2): min-max-normalized
   weighted score fusion (w_dense 0.75–0.80) reaches 0.7430, above
   dense alone (+0.012, CI excludes 0) and hybrid+rerank, at fusion
   latency instead of ~3s/query. The gain is a plateau across weights
   and survives z-score normalization but not max-normalization, so
   the claim must name the normalization. Weighted RRF never beats
   dense (best +0.0002, p=0.93); dense+rerank equals dense (p=0.98).
   Full tables + error analysis: `results/RESULTS-v0.2.md`.
7. **Evidence completeness is a different axis** (v0.3 pilot): on
   clause-structured insurance questions, dense e5's MIRACL ranking
   lead does not carry over to CER@5 (0.7333 vs 0.8000 for
   BM25-lemma and score fusion, n=30, provisional annotations).
   Finding the main passage is not the same as assembling every
   clause an answer needs.

## Roadmap (v0.4)

- Expand the insurance evidence set to 100–150 questions with 3-slot
  cases, full human verification, and a double-annotated slice for
  agreement; only then claim CER system rankings
- Graph-expansion baseline (follow clause cross-references from top-k,
  cf. arXiv:2612.15075) against the fusion baseline on CER
- Larger e5; test whether the score-fusion gain survives scale-up
- Full-corpus run (2.2M docs) with an inverted-index engine (e.g. Pyserini/BM25S)
- Calibrate the lexical faithfulness check against human/LLM judgments
- HF Space demo; error analysis per query type
