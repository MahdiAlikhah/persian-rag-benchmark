import importlib.util, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from persian_rag.tokenize import raw_tokenize, RisheTokenizer
from persian_rag.retrievers import BM25, Tfidf, rrf
from persian_rag.metrics import (
    bootstrap_ci, evaluate, mrr, ndcg_at_k, paired_bootstrap,
    per_query_scores, recall_at_k,
)

DOCS = [["تهران", "پایتخت", "ایران"], ["اصفهان", "شهر", "تاریخی"], ["تهران", "شهر", "بزرگ"]]

class TestRetrievers(unittest.TestCase):
    def test_bm25_ranks_match_first(self):
        hits = BM25(DOCS).search(["پایتخت"])
        self.assertEqual(hits[0][0], 0)
    def test_tfidf_ranks_match_first(self):
        hits = Tfidf(DOCS).search(["تاریخی"])
        self.assertEqual(hits[0][0], 1)
    def test_rrf_merges(self):
        merged = rrf([[(0, 1.0), (1, 0.5)], [(1, 1.0), (0, 0.5)]])
        self.assertEqual({d for d, _ in merged}, {0, 1})
    def test_rrf_weighted_prefers_heavy_ranking(self):
        merged = rrf([[(0, 1.0)], [(1, 1.0)]], weights=[3.0, 1.0])
        self.assertEqual(merged[0][0], 0)
    def test_rrf_weight_length_mismatch(self):
        with self.assertRaises(ValueError):
            rrf([[(0, 1.0)]], weights=[1.0, 2.0])
    def test_no_match_empty(self):
        self.assertEqual(BM25(DOCS).search(["ناموجود"]), [])

class TestMetrics(unittest.TestCase):
    qrels = {"a": 2, "b": 1, "c": 0}
    def test_perfect_ndcg(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c"], self.qrels), 1.0)
    def test_recall_and_mrr(self):
        self.assertAlmostEqual(recall_at_k(["c", "a"], self.qrels, k=2), 0.5)
        self.assertAlmostEqual(mrr(["c", "b"], self.qrels), 0.5)
    def test_evaluate(self):
        m = evaluate({"q1": ["a", "b"]}, {"q1": self.qrels})
        self.assertEqual(m["queries"], 1)
    def test_per_query_and_bootstrap(self):
        scores = per_query_scores({"q1": ["a", "b"]}, {"q1": self.qrels})
        self.assertAlmostEqual(scores["q1"]["nDCG@10"], 1.0)
        low, high = bootstrap_ci([0.0, 1.0], n_resamples=100, seed=7)
        self.assertLessEqual(low, 0.5)
        self.assertLessEqual(0.5, high)
        self.assertEqual(bootstrap_ci([0.25]), (0.25, 0.25))
    def test_paired_bootstrap_detects_consistent_delta(self):
        a = {f"q{i}": {"nDCG@10": 0.8} for i in range(20)}
        b = {f"q{i}": {"nDCG@10": 0.6} for i in range(20)}
        result = paired_bootstrap(a, b, n_resamples=200, seed=7)
        self.assertAlmostEqual(result["mean_delta"], 0.2)
        self.assertAlmostEqual(result["ci_low"], 0.2)
        self.assertAlmostEqual(result["ci_high"], 0.2)
        self.assertLess(result["p_value"], 0.05)

class TestTokenizeAndAgent(unittest.TestCase):
    def test_raw(self):
        self.assertIn("تهران", raw_tokenize("تهران، ایران!"))
    def test_rishe_normalizes_arabic_yeh(self):
        tok = RisheTokenizer()
        if tok.available:
            self.assertTrue(any("کتاب" in t for t in tok("كتاب‌هاي من")))

class TestEvaluateRunCli(unittest.TestCase):
    def test_loads_trec_json_and_bom(self):
        root = Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location(
            "evaluate_run", root / "scripts" / "evaluate_run.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            qrels = tmp / "qrels.tsv"
            qrels.write_text("q1 0 a 2\nq1 0 b 1\n", encoding="utf-8-sig")
            trec = tmp / "run.trec"
            trec.write_text("q1 Q0 b 2 9 run\nq1 Q0 a 1 10 run\n", encoding="utf-8-sig")
            json_run = tmp / "run.json"
            json_run.write_text('{"q1": ["a", "b"]}', encoding="utf-8-sig")
            self.assertEqual(
                module.load_qrels(qrels), {"q1": {"a": 2, "b": 1}})
            self.assertEqual(module.load_run(trec), {"q1": ["a", "b"]})
            self.assertEqual(module.load_run(json_run), {"q1": ["a", "b"]})

if __name__ == "__main__":
    unittest.main()

class TestDensePure(unittest.TestCase):
    def test_cosine_topk_and_rerank_order(self):
        try:
            import numpy as np
            from persian_rag.dense import cosine_topk, rerank_order, fingerprint
        except ImportError:
            self.skipTest("numpy not installed (v2 optional dep)")
        docs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)
        hits = cosine_topk(np.array([1.0, 0.0], dtype=np.float32), docs, top_k=2)
        self.assertEqual([h[0] for h in hits], [0, 2])
        self.assertAlmostEqual(hits[0][1], 1.0, places=5)
        self.assertEqual(rerank_order([0.1, 2.0, -1.0]), [1, 0, 2])
        self.assertNotEqual(fingerprint("m", ["a"], "query: "),
                            fingerprint("m", ["a"], "passage: "))
