# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-19

### Added
- `persian-rag-evidence` CLI (`persian_rag/evaluate_evidence.py` +
  `scripts/evaluate_evidence.py` wrapper): scores TREC/JSON runs
  against evidence-slot annotations (pilot JSONL schema or JSON
  `{qid: [slots]}`), reporting CER@k, EvidenceRecall@k,
  NearComplete@k and PPR@k with bootstrap 95% CIs, missing-query
  counts, and paired CER/EvidenceRecall comparisons for two or more
  runs. Also accepts the insurance-pilot baseline container
  (`{"runs": {system: run}}`). `--ks` (default 5,10) and `--json`
  options; malformed evidence fails with file/line errors.
- README surfacing: multi-evidence headline with pilot
  numbers and provisional-annotation caveat, a "Multi-evidence
  evaluation" section with CLI usage, corrected test count, and a
  v0.4 roadmap replacing the stale v3 list.

## [0.3.0] - 2026-12-14

### Added
- Multi-evidence metrics in `persian_rag/metrics.py`: `cer_at_k`,
  `evidence_recall_at_k`, `near_complete_at_k`,
  `primary_passage_recall_at_k`, `evaluate_evidence(run, evidence, ks)`
  with duplicate-safe top-k and exactly-one-primary validation.
- Clause-structured insurance corpus: `scripts/download_insurance_corpus.py`
  scrapes 20 Supreme Insurance Council (Iran) regulations across 9 branches
  into 314 article-level passages with ordinal docids (transcription typos
  caveat in `data/insurance-manifest.json`).
- 30-question insurance evidence pilot (`results/evidence-insurance-pilot-v0.3.jsonl`,
  `INSURANCE-PILOT-v0.3.md`, baseline runs JSON): 24/30 multi-slot (80%,
  clears the 30% gate MIRACL failed at 18%); machine-authored, human-reviewed,
  passage-spot-checked. Baselines: BM25-lemma CER@5 0.8000, dense_e5 0.7333,
  score-fusion (w=0.80) 0.8000 with best EvidenceRecall@5 0.8833.
- 39-question MIRACL-fa LLM-proposed pilot documenting the single-slot yield
  ceiling on Wikipedia QA (`results/evidence-pilot-v0.3.json`).
- `docs/V0.3-MULTI-EVIDENCE.md` design/schema/guidelines and
  `docs/pilot-candidate-screen.md` candidate screen.
- GitHub Release auto-creation after a successful PyPI publish
  (`.github/workflows/workflow.yml` `release` job).

### Notes
- Insurance pilot CER numbers are provisional until full human verification;
  annotations are machine-authored + reviewed (`ai-draft-unverified+mahdi-review`).

## [0.2.0]

### Added
- `persian_rag.score_fusion` (min-max/zscore/max normalized weighted score
  fusion) with unit tests; suite at 24 tests.
- `scripts/run_benchmark_v0_2.py` (anchors, weighted RRF + score-fusion
  sweeps, rerank, error analysis) and verified results
  (`results/results-v0.2.json`, `RESULTS-v0.2.md`): min-max score fusion
  beats dense alone (0.7430, CI excludes 0) at ~1/46 reranker latency;
  weighted RRF negative result; dense+rerank null.

## [0.1.0]

### Added
- Initial release: BM25/TF-IDF/RRF retrievers, Rishe tokenization metrics
  with bootstrap CIs and paired comparisons, lexical faithfulness checker,
  `persian-rag-eval` / `persian-rag-faithfulness` CLIs, v1/v2 benchmark
  results with saved per-query runs.
