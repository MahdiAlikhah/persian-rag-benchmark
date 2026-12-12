# Results â€” pooled MIRACL-fa dev subset (actual runs)

Docs: 11405 (6405 judged + 5000 sampled distractors) Â· Queries: 632 Â· Rishe 1.1.5

## v1 â€” lexical

| System | nDCG@10 | Recall@100 | MRR | ms/query |
|---|---|---|---|---|
| bm25_raw | 0.5399 | 0.9247 | 0.5126 | 14.18 |
| bm25_rishe | 0.5564 | 0.9282 | 0.5341 | 12.13 |
| bm25_rishe_lemma | 0.5928 | 0.9551 | 0.5645 | 13.79 |
| tfidf_rishe | 0.5305 | 0.9306 | 0.5029 | 11.57 |
| hybrid_rrf | 0.5565 | 0.9279 | 0.5269 | 27.4 |

## v2 â€” dense + hybrid + rerank

Dense: `intfloat/multilingual-e5-small` (384d, exact cosine, doc indexing 421.5s first run, embeddings cached thereafter). Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` on hybrid top-50. CPU: 4 cores, ONNX Runtime qint8 AVX512-VNNI. Latency is sequential single-query wall time after warmup; indexing excluded.

| System | nDCG@10 | Recall@100 | MRR | ms/query |
|---|---|---|---|---|
| dense_e5 | 0.7311 | 0.9949 | 0.6976 | 56.91 |
| hybrid_bm25lemma_dense_rrf | 0.6989 | 0.9984 | 0.6633 | 110.88 |
| hybrid_rerank50 | 0.7397 | 0.9984 | 0.7065 | 3082.55 |

Stage latency ms/query: BM25-lemma 53.77, dense encode+search 56.91, RRF 0.2, rerank-50 2971.67.

> Pooled subset, NOT full-corpus MIRACL. Numbers are inflated relative to the full corpus and not leaderboard-comparable; only between-system comparison on this subset is valid. TF-IDF (v1) is sparse lexical, not dense. Reranking reorders the hybrid top-50, so its Recall@100 equals the hybrid's by construction. Doc text truncated at the embedding model's 256-token limit; reranker pairs likewise truncated at 256 tokens. Quantized (qint8) inference may differ slightly from fp32. Latency measured on a shared/throttled 4-core CPU and is indicative, not a serving benchmark (note BM25 stage 53.8 ms/query here vs 13.8 in the v1 run).

