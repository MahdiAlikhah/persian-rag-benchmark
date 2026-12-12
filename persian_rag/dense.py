"""Dense retrieval + cross-encoder reranking (v2), ONNX Runtime CPU.

Models run as their published qint8 AVX512-VNNI ONNX exports — disclosed
in results, since quantized inference can differ slightly from fp32.
onnxruntime/transformers are imported lazily so v1 lexical code and
unit tests run without them.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

DENSE_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
ONNX_FILE = "onnx/model_qint8_avx512_vnni.onnx"
DENSE_MAX_TOKENS = 256
RERANK_MAX_TOKENS = 256


def fingerprint(model: str, texts: list[str], prefix: str) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(ONNX_FILE.encode())
    h.update(prefix.encode())
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def cosine_topk(query_vec: np.ndarray, doc_vecs: np.ndarray,
                top_k: int = 100) -> list[tuple[int, float]]:
    q = np.asarray(query_vec, dtype=np.float32).ravel()
    q = q / (np.linalg.norm(q) or 1.0)
    scores = doc_vecs @ q
    k = min(top_k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]


def rerank_order(scores) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -float(scores[i]))


def _session(model_name: str):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    path = hf_hub_download(model_name, ONNX_FILE)
    tok = AutoTokenizer.from_pretrained(model_name)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    return tok, sess, [i.name for i in sess.get_inputs()]


def _feeds(enc, input_names):
    feeds = {k: enc[k].astype(np.int64) for k in enc if k in input_names}
    if "token_type_ids" in input_names and "token_type_ids" not in feeds:
        # XLM-R tokenizers omit token_type_ids; the ONNX graph wants zeros.
        feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
    return feeds


class DenseRetriever:
    """multilingual-e5-small bi-encoder (ONNX qint8). e5 requires
    'query: ' / 'passage: ' prefixes."""

    def __init__(self, model_name: str = DENSE_MODEL, cache_dir: Path | None = None):
        t0 = time.perf_counter()
        self.tok, self.sess, self.input_names = _session(model_name)
        self.model_load_s = time.perf_counter() - t0
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.doc_vecs: np.ndarray | None = None
        self.index_s: float | None = None
        self.from_cache = False

    def _encode(self, texts: list[str], prefix: str, batch_size: int = 64) -> np.ndarray:
        prefixed = [prefix + t for t in texts]
        order = sorted(range(len(prefixed)), key=lambda i: len(prefixed[i]))
        res: list[np.ndarray | None] = [None] * len(prefixed)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tok([prefixed[i] for i in idx], padding=True,
                           truncation=True, max_length=DENSE_MAX_TOKENS,
                           return_tensors="np")
            hidden = self.sess.run(None, _feeds(enc, self.input_names))[0]
            mask = enc["attention_mask"][..., None].astype(np.float32)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            for j, i in enumerate(idx):
                res[i] = pooled[j].astype(np.float32)
        return np.stack(res)

    def index(self, texts: list[str]) -> np.ndarray:
        fp = fingerprint(self.model_name, texts, "passage: ")
        cache_file = meta_file = None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            slug = self.model_name.replace("/", "_")
            cache_file = self.cache_dir / f"{slug}-docs.npy"
            meta_file = self.cache_dir / f"{slug}-docs.meta.json"
            if cache_file.exists() and meta_file.exists():
                meta = json.loads(meta_file.read_text())
                if meta.get("fingerprint") == fp and meta.get("n_docs") == len(texts):
                    self.doc_vecs = np.load(cache_file)
                    self.from_cache = True
                    self.index_s = meta.get("index_s", 0.0)
                    return self.doc_vecs
        t0 = time.perf_counter()
        self.doc_vecs = self._encode(texts, "passage: ")
        self.index_s = time.perf_counter() - t0
        if cache_file is not None:
            np.save(cache_file, self.doc_vecs)
            meta_file.write_text(json.dumps({
                "model": self.model_name, "onnx_file": ONNX_FILE,
                "fingerprint": fp, "n_docs": len(texts),
                "dim": int(self.doc_vecs.shape[1]), "prefix": "passage: ",
                "max_tokens": DENSE_MAX_TOKENS, "index_s": round(self.index_s,2),
            }, indent=2))
        return self.doc_vecs

    def search(self, query: str, top_k: int = 100) -> list[tuple[int, float]]:
        if self.doc_vecs is None:
            raise RuntimeError("call index() first")
        qv = self._encode([query], "query: ", batch_size=1)[0]
        return cosine_topk(qv, self.doc_vecs, top_k)


class CrossEncoderReranker:
    """Multilingual mMARCO MiniLM cross-encoder (ONNX qint8), CPU."""

    def __init__(self, model_name: str = RERANK_MODEL):
        t0 = time.perf_counter()
        self.tok, self.sess, self.input_names = _session(model_name)
        self.model_load_s = time.perf_counter() - t0
        self.model_name = model_name

    def score_pairs(self, query: str, doc_texts: list[str],
                    batch_size: int = 8) -> list[float]:  # sorted sub-batches: less padding
        order = sorted(range(len(doc_texts)), key=lambda i: len(doc_texts[i]))
        res = [0.0] * len(doc_texts)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tok([query] * len(idx), [doc_texts[i] for i in idx],
                           padding=True, truncation=True,
                           max_length=RERANK_MAX_TOKENS, return_tensors="np")
            logits = self.sess.run(None, _feeds(enc, self.input_names))[0].ravel()
            for j, i in enumerate(idx):
                res[i] = float(logits[j])
        return res

    def rerank(self, query: str, candidates: list[tuple[int, float]],
               texts: list[str], top_n: int = 50) -> list[tuple[int, float]]:
        """Rerank first `top_n`; rest keep order, so Recall@100 is
        unchanged by design."""
        head, tail = candidates[:top_n], candidates[top_n:]
        if not head:
            return candidates
        scores = self.score_pairs(query, [texts[i] for i, _ in head])
        order = rerank_order(scores)
        return [(head[i][0], float(scores[i])) for i in order] + tail
