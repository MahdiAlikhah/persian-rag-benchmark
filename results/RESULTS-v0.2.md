# Results v0.2 — weighted fusion, dense rerank, error analysis

Pooled MIRACL-fa dev subset (same as v0.1): 11405 docs, 632 queries, Rishe 1.1.5, `intfloat/multilingual-e5-small` + `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (qint8 ONNX CPU). Run 2026-12-13. Local/unpublished; v0.1 files untouched.

## Anchor reproduction

| System | nDCG@10 | Recall@100 | MRR | ms/query (this session) |
|---|---|---|---|---|
| bm25_raw (recomputed) | 0.5399 | 0.9247 | 0.5126 | 15.57 |
| bm25_rishe (recomputed) | 0.5564 | 0.9282 | 0.5341 | 15.07 |
| bm25_rishe_lemma (recomputed) | 0.5928 | 0.9551 | 0.5645 | 19.0 |
| dense_e5 (recomputed) | 0.7311 | 0.9949 | 0.6976 | 46.59 |
| hybrid RRF equal-weight (recomputed) | 0.6989 | 0.9984 | 0.6633 | — |
| hybrid_rerank50 (cached v2 run, re-evaluated) | 0.7397 | 0.9984 | 0.7065 | 3082.55 (v2) |

Drift vs v0.1: dense top-100 identical for 100.0% of queries (mean top-10 overlap 1.000); BM25-lemma identical top-100 for 100.0%; recomputed equal-RRF hybrid identical for 100.0%.

## Weighted RRF sweep (BM25-lemma + dense)

score = (1-w)/(60+rank_bm25) + w/(60+rank_dense); candidate pool = union of both top-100s. Bootstrap = paired per-query nDCG@10 diff vs dense alone (10k resamples, seed 42).

| w_dense | nDCG@10 | Recall@100 | MRR | ΔnDCG vs dense | 95% CI | p |
|---|---|---|---|---|---|---|
| 0.50 | 0.6989 | 0.9984 | 0.6633 | -0.0322 | [-0.0516, -0.0130] | 0.001 |
| 0.55 | 0.7097 | 0.9984 | 0.6784 | -0.0214 | [-0.0397, -0.0035] | 0.018 |
| 0.60 | 0.7139 | 0.9984 | 0.6803 | -0.0172 | [-0.0348, +0.0001] | 0.052 |
| 0.65 | 0.7203 | 0.9984 | 0.6873 | -0.0108 | [-0.0275, +0.0056] | 0.210 |
| 0.70 | 0.7256 | 0.9953 | 0.6950 | -0.0055 | [-0.0210, +0.0095] | 0.478 |
| 0.75 | 0.7262 | 0.9949 | 0.6935 | -0.0049 | [-0.0184, +0.0084] | 0.469 |
| 0.80 | 0.7242 | 0.9949 | 0.6911 | -0.0069 | [-0.0183, +0.0043] | 0.232 |
| 0.85 | 0.7267 | 0.9949 | 0.6916 | -0.0044 | [-0.0142, +0.0049] | 0.370 |
| 0.90 | 0.7289 | 0.9949 | 0.6883 | -0.0021 | [-0.0090, +0.0045] | 0.544 |
| 0.95 | 0.7313 | 0.9949 | 0.6939 | +0.0002 | [-0.0044, +0.0046] | 0.932 |
| 1.00 (dense alone) | 0.7311 | 0.9949 | 0.6976 | — | — | — |

## Weighted score fusion (secondary check)

Min-max-normalized top-100 scores per system, missing doc = 0, weighted sum.

| w_dense | nDCG@10 | Recall@100 | MRR | ΔnDCG vs dense | 95% CI | p |
|---|---|---|---|---|---|---|
| 0.50 | 0.7185 | 0.9984 | 0.6736 | -0.0126 | [-0.0302, +0.0045] | 0.159 |
| 0.55 | 0.7279 | 0.9984 | 0.6854 | -0.0032 | [-0.0196, +0.0129] | 0.698 |
| 0.60 | 0.7341 | 0.9984 | 0.6952 | +0.0031 | [-0.0118, +0.0178] | 0.693 |
| 0.65 | 0.7380 | 0.9984 | 0.6995 | +0.0069 | [-0.0061, +0.0198] | 0.308 |
| 0.70 | 0.7402 | 0.9984 | 0.7001 | +0.0091 | [-0.0022, +0.0204] | 0.117 |
| 0.75 | 0.7430 | 0.9984 | 0.7068 | +0.0120 | [+0.0019, +0.0221] | 0.018 |
| 0.80 | 0.7430 | 0.9984 | 0.7092 | +0.0119 | [+0.0031, +0.0209] | 0.008 |
| 0.85 | 0.7409 | 0.9984 | 0.7054 | +0.0098 | [+0.0025, +0.0172] | 0.010 |
| 0.90 | 0.7400 | 0.9984 | 0.7082 | +0.0090 | [+0.0027, +0.0154] | 0.005 |
| 0.95 | 0.7380 | 0.9984 | 0.7035 | +0.0069 | [+0.0020, +0.0120] | 0.005 |

## Fusion robustness

Score-fusion gain by normalization (bootstrap vs dense):

| norm | w_dense | nDCG@10 | Recall@100 | MRR | ΔnDCG | p |
|---|---|---|---|---|---|---|
| minmax | 0.70 | 0.7402 | 0.9984 | 0.7001 | +0.0091 | 0.117 |
| minmax | 0.75 | 0.7430 | 0.9984 | 0.7068 | +0.0120 | 0.018 |
| minmax | 0.80 | 0.7430 | 0.9984 | 0.7092 | +0.0119 | 0.008 |
| minmax | 0.85 | 0.7409 | 0.9984 | 0.7054 | +0.0098 | 0.010 |
| max | 0.70 | 0.6716 | 0.9949 | 0.6266 | -0.0595 | 0.000 |
| max | 0.75 | 0.6807 | 0.9949 | 0.6361 | -0.0504 | 0.000 |
| max | 0.80 | 0.6901 | 0.9949 | 0.6478 | -0.0410 | 0.000 |
| max | 0.85 | 0.7026 | 0.9949 | 0.6607 | -0.0285 | 0.004 |
| zscore | 0.70 | 0.7401 | 0.9984 | 0.7002 | +0.0090 | 0.146 |
| zscore | 0.75 | 0.7422 | 0.9984 | 0.7037 | +0.0111 | 0.031 |
| zscore | 0.80 | 0.7439 | 0.9984 | 0.7107 | +0.0128 | 0.005 |
| zscore | 0.85 | 0.7405 | 0.9984 | 0.7065 | +0.0094 | 0.018 |

Min-max score fusion, fine grid: w=0.675: 0.7390, w=0.700: 0.7402, w=0.725: 0.7419, w=0.750: 0.7430, w=0.775: 0.7433, w=0.800: 0.7430, w=0.825: 0.7418, w=0.850: 0.7409.

Weighted RRF by k: k=10,w=0.70: 0.7370, k=10,w=0.80: 0.7357, k=10,w=0.90: 0.7343, k=30,w=0.70: 0.7308, k=30,w=0.80: 0.7309, k=30,w=0.90: 0.7330, k=60,w=0.70: 0.7256, k=60,w=0.80: 0.7242, k=60,w=0.90: 0.7289, k=100,w=0.70: 0.7235, k=100,w=0.80: 0.7196, k=100,w=0.90: 0.7268.


## Rerank dense-only top-50 vs hybrid top-50

| System | nDCG@10 | Recall@100 | MRR | total ms/query | ΔnDCG vs dense (95% CI, p) |
|---|---|---|---|---|---|
| dense_e5 | 0.7311 | 0.9949 | 0.6976 | 46.59 | — |
| dense_rerank50 | 0.7307 | 0.9949 | 0.6979 | 3038.16 | -0.0003 [-0.0201, +0.0196], p=0.983 |
| hybrid_rerank50 (v2 cached run) | 0.7397 | 0.9984 | 0.7065 | 3082.55 (v2 session) | +0.0086 [-0.0115, +0.0287], p=0.394 |

Rerank stage this session: 2991.57 ms/query (v2 session: 2971.67 ms/query; shared-CPU load differs, latency indicative only). Reranking reorders top-50 only, so Recall@100 is unchanged by construction.

## Per-query error analysis

Lemma vs raw BM25: mean ΔnDCG@10 +0.0529 [+0.0375, +0.0691], p=0.000; wins>0.01: 236, losses<-0.01: 131, ties: 265 (of 632).
Lemmatization alone (lemma vs Rishe tokenization): mean Δ +0.0363 [+0.0225, +0.0506]; wins 197, losses 129, ties 306. Query length (raw tokens): min 4, median 8, max 16.
Dense vs BM25-lemma: mean Δ +0.1383; nDCG@10=0 queries — raw 102, lemma 78, dense 17; dense worse than lemma by >0.01 on 161 queries, better on 361.

### By query length (raw tokens)

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| <=3 | 0 | — | — | — | — | — |
| 4-6 | 143 | 0.5580 | 0.6347 | +0.0766 | 0.7291 | +0.0945 |
| 7-10 | 410 | 0.5395 | 0.5841 | +0.0446 | 0.7372 | +0.1530 |
| >10 | 79 | 0.5086 | 0.5617 | +0.0531 | 0.7030 | +0.1414 |

### By fraction of query tokens changed by lemmatizer

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| 0 | 75 | 0.5557 | 0.6048 | +0.0491 | 0.7342 | +0.1294 |
| <=0.34 | 477 | 0.5515 | 0.5944 | +0.0428 | 0.7368 | +0.1425 |
| <=0.67 | 79 | 0.4486 | 0.5665 | +0.1180 | 0.6899 | +0.1234 |
| >0.67 | 1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | +0.0000 |

### Contains digit

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| True | 3 | 0.8791 | 0.9663 | +0.0872 | 0.8571 | -0.1092 |
| False | 629 | 0.5382 | 0.5910 | +0.0527 | 0.7305 | +0.1395 |

### Contains Latin letters

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| True | 1 | 1.0000 | 1.0000 | +0.0000 | 1.0000 | +0.0000 |
| False | 631 | 0.5391 | 0.5921 | +0.0530 | 0.7307 | +0.1385 |

### Contains ZWNJ

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| True | 62 | 0.5922 | 0.6256 | +0.0334 | 0.6898 | +0.0642 |
| False | 570 | 0.5342 | 0.5892 | +0.0550 | 0.7356 | +0.1464 |

### Contains Arabic-script variants (ي ك ة ؤ إ أ)

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| True | 6 | 0.5655 | 0.5890 | +0.0235 | 0.8528 | +0.2638 |
| False | 626 | 0.5396 | 0.5928 | +0.0532 | 0.7299 | +0.1371 |

### Contains quotes

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| True | 2 | 0.6853 | 0.7853 | +0.1000 | 0.9158 | +0.1305 |
| False | 630 | 0.5394 | 0.5921 | +0.0528 | 0.7305 | +0.1383 |

### Contains colloquial marker

| bucket | n | raw | lemma | lemma-raw | dense | dense-lemma |
|---|---|---|---|---|---|---|
| True | 0 | — | — | — | — | — |
| False | 632 | 0.5399 | 0.5928 | +0.0529 | 0.7311 | +0.1383 |

### Examples: Lemma helps most

- `4834055#0` سامورایی ها به چه اصولی معتقد بودند؟ — raw 0.000, lemma 1.000, dense 0.387 (relevant docs: 1)
- `4106300#0` سنتزهای نامتقارن چگونه ایجاد می شوند؟ — raw 0.000, lemma 1.000, dense 1.000 (relevant docs: 1)
- `5887#0` کانگوروها در چه قاره ای زندگی می کنند؟ — raw 0.000, lemma 1.000, dense 0.631 (relevant docs: 1)
- `348887#0` ویروسها چگونه منتشر میشوند؟ — raw 0.000, lemma 1.000, dense 0.631 (relevant docs: 1)
- `4989417#0` پروتستان و کاتولیک چه اختلاف عقایدی ارند؟ — raw 0.000, lemma 1.000, dense 1.000 (relevant docs: 1)
- `5714386#0` برنامه های شبکه بی بی سی  شامل چه برنامه هایی است؟ — raw 0.000, lemma 0.877, dense 1.000 (relevant docs: 2)

### Examples: Lemma hurts most

- `1984479#0` اولین ترانه ایمَجین دِرَگِنْز چه نام دارد؟ — raw 1.000, lemma 0.356, dense 1.000 (relevant docs: 1)
- `284571#0` ابراهیم گلستان از چه سبکی در نوشته هایش استفاده میکند؟ — raw 1.000, lemma 0.431, dense 1.000 (relevant docs: 1)
- `39849#0` انواع میکروسکوپ ها را نام ببرید؟ — raw 1.000, lemma 0.500, dense 0.631 (relevant docs: 1)
- `3855737#0` شبکه‌های ارتباط تلفنی و شبکه‌های اجتماعیچگونه به هم وصل می شوند؟ — raw 0.613, lemma 0.177, dense 0.544 (relevant docs: 2)
- `5439948#0` لباس سنتی کرد از چه خصوصیاتی برخوردار است؟ — raw 0.423, lemma 0.000, dense 0.442 (relevant docs: 2)
- `470964#0` مناطق ماوراءالنهر به چه مناطقی گفته می شد؟ — raw 0.712, lemma 0.315, dense 0.906 (relevant docs: 3)

### Examples: Dense nDCG=0, lemma good

- `63732#0` اثر شبکه چیست و چطور روی حوزه ارزهای دیجیتال تاثیر می‌گذارد؟ — raw 0.631, lemma 0.631, dense 0.000 (relevant docs: 1)
- `5330125#0` ثقات در لغت نامه دهخدا به چه معنی است؟ — raw 0.333, lemma 0.500, dense 0.000 (relevant docs: 1)
- `863801#0` آهنگ باران عشق ساخته کیست؟ — raw 0.387, lemma 0.500, dense 0.000 (relevant docs: 1)
- `327244#0` کشتار دانشگاه کونترال در چه تاریخی اتفاق افتاد؟ — raw 0.631, lemma 0.500, dense 0.000 (relevant docs: 1)
- `2124646#0` طبق استاندارد طبقه‌بندی متحد خاک، ماسه به چند گروه طبقه بندی می شود؟ — raw 0.631, lemma 0.431, dense 0.000 (relevant docs: 1)
- `4382756#0` ورزش های غیر هوازی چه تاثیری بر سوزاندن چربی دارد؟ — raw 0.316, lemma 0.333, dense 0.000 (relevant docs: 1)

### Examples: Lemma nDCG=0, dense good

- `113314#0` سازمان اطلاعاتی ایران چه وظایفی دارد؟ — raw 0.000, lemma 0.000, dense 1.000 (relevant docs: 2)
- `5184732#0` برندگان مسابقه تلنگ بر چه اساسی انتخاب می شوند؟ — raw 0.000, lemma 0.000, dense 1.000 (relevant docs: 2)
- `264663#0` پیشوند و پسوند چه تاثیری بر کعنای کلمه دارند؟ — raw 0.316, lemma 0.000, dense 1.000 (relevant docs: 1)
- `5750287#0` ایران چند استان و چند شهر دارد؟ — raw 0.000, lemma 0.000, dense 1.000 (relevant docs: 1)
- `2690049#0` جنیفر لوپز در چه سالی اولین ترانه خود را منتشر کرد؟ — raw 0.289, lemma 0.000, dense 1.000 (relevant docs: 1)
- `231061#0` اولین پادشاه آشوری چه نام داشت؟ — raw 0.000, lemma 0.000, dense 1.000 (relevant docs: 1)

## Limits

> Pooled subset, NOT full-corpus MIRACL: metrics inflated and not leaderboard-comparable; only between-system comparison on this subset is valid. Quantized qint8 ONNX inference, 256-token truncation. Latency on a shared CPU, indicative only. Best fusion weight is selected on the same dev queries it is evaluated on (post-hoc); its bootstrap CI does not correct for sweep selection. Feature buckets are computable proxies (e.g. Latin letters / quotes for entity-like queries), not gold annotations.

