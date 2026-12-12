import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from persian_rag.tokenize import raw_tokenize, RisheTokenizer
from persian_rag.retrievers import BM25, Tfidf, rrf
from persian_rag.metrics import ndcg_at_k, recall_at_k, mrr, evaluate
from persian_rag.agent import CitationAgent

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

class TestTokenizeAndAgent(unittest.TestCase):
    def test_raw(self):
        self.assertIn("تهران", raw_tokenize("تهران، ایران!"))
    def test_rishe_normalizes_arabic_yeh(self):
        tok = RisheTokenizer()
        if tok.available:
            self.assertTrue(any("کتاب" in t for t in tok("كتاب‌هاي من")))
    def test_agent_cites(self):
        docs = [{"docid": "d1", "title": "تهران", "text": "تهران پایتخت ایران است. شهر بزرگی است."},
                {"docid": "d2", "title": "اصفهان", "text": "اصفهان شهر تاریخی است."},
                {"docid": "d3", "title": "شیراز", "text": "شیراز شهر شعر است."}]
        tok = RisheTokenizer()
        bm = BM25([tok(d["title"] + " " + d["text"]) for d in docs])
        state = CitationAgent(bm.search, docs, tok).run("پایتخت ایران کجاست؟")
        self.assertIn("d1", state.citations)
        self.assertIn("[d1]", state.answer)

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
