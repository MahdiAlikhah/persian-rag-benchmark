import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from persian_rag.tokenize import raw_tokenize, RisheTokenizer
from persian_rag.retrievers import BM25, Tfidf, rrf, score_fusion
from persian_rag.faithfulness import evaluate_answers, score_answer
from persian_rag import evaluate_answers as evaluate_answers_cli
from persian_rag import evaluate_evidence as evaluate_evidence_cli
from persian_rag import evaluate_run as evaluate_run_cli
from persian_rag.metrics import (
    ndcg_at_k, recall_at_k, mrr, evaluate, per_query_scores, bootstrap_ci,
    paired_bootstrap, evidence_recall_at_k, cer_at_k, near_complete_at_k,
    primary_passage_recall_at_k, evaluate_evidence)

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
    def test_score_fusion_weights_dense_and_keeps_bm25_only_docs(self):
        bm = [(0, 10.0), (1, 5.0)]
        dense = [(1, 0.9), (2, 0.1)]
        fused = score_fusion(bm, dense, w_dense=0.8)
        # doc1: 0.2*0 + 0.8*1 = 0.8; doc0: 0.2*1 + 0.8*0 = 0.2; doc2: 0
        self.assertEqual([d for d, _ in fused], [1, 0, 2])
        self.assertAlmostEqual(fused[0][1], 0.8)
    def test_score_fusion_norm_variants(self):
        bm = [(0, 10.0), (1, 5.0)]
        dense = [(0, 0.5), (1, 0.5)]
        self.assertEqual(score_fusion(bm, dense, 0.5, norm="max")[0][0], 0)
        self.assertEqual(score_fusion(bm, dense, 0.5, norm="zscore")[0][0], 0)
        with self.assertRaises(ValueError):
            score_fusion(bm, dense, 0.5, norm="bogus")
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
    def test_evidence_metrics_flat_alternatives_and_dicts(self):
        ranked = ["d1", "d2", "d3"]
        # flat set = 2 of 3 required docs found
        self.assertAlmostEqual(evidence_recall_at_k(ranked, ["d1", "d2", "d9"]), 2/3)
        self.assertEqual(cer_at_k(ranked, ["d1", "d2", "d9"]), 0.0)
        # collection slot: d9 satisfied by its alternative d3
        self.assertAlmostEqual(evidence_recall_at_k(ranked, ["d1", ["d9", "d3"]]), 1.0)
        self.assertEqual(cer_at_k(ranked, ["d1", ["d9", "d3"]]), 1.0)
        # dict slot form: d9 slot unsatisfied, d1/d2 slot satisfied
        slots = [{"acceptable_docids": ["d9"], "primary": False},
                 {"acceptable_docids": ["d1", "d2"], "primary": True}]
        self.assertAlmostEqual(evidence_recall_at_k(ranked, slots), 0.5)
        self.assertEqual(cer_at_k(ranked, slots), 0.0)
        # annotation record form
        self.assertEqual(cer_at_k(ranked, {"evidence_slots": ["d1", "d2"]}), 1.0)
    def test_evidence_duplicates_do_not_consume_k(self):
        self.assertEqual(cer_at_k(["d1", "d1", "d1", "d2", "d3"],
                                  ["d1", "d2", "d3"], k=3), 1.0)
    def test_evidence_near_complete_and_empty_raises(self):
        self.assertEqual(near_complete_at_k(["d1"], ["d1", "d2"]), 1.0)
        self.assertEqual(near_complete_at_k(["d1"], ["d1", "d2", "d3"]), 0.0)
        with self.assertRaises(ValueError):
            evidence_recall_at_k(["d1"], [])
        with self.assertRaises(ValueError):
            evidence_recall_at_k(["d1"], [{"acceptable_docids": []}])
    def test_ppr_requires_exactly_one_primary(self):
        slots = [{"acceptable_docids": ["d1"], "primary": True},
                 {"acceptable_docids": ["d9"]}]
        self.assertEqual(primary_passage_recall_at_k(["d1", "d2"], slots), 1.0)
        self.assertEqual(primary_passage_recall_at_k(
            ["d2", "d1"], slots, k=1), 0.0)  # primary outside top-1
        with self.assertRaises(ValueError):
            primary_passage_recall_at_k(["d1"], ["d1"])  # no primary
        with self.assertRaises(ValueError):
            primary_passage_recall_at_k(
                ["d1"], [{"acceptable_docids": ["d1"], "primary": True},
                         {"acceptable_docids": ["d2"], "primary": True}])
    def test_evaluate_evidence_aggregate(self):
        run = {"q1": ["d1", "d2"], "q2": ["d1"], "q3": ["d1"], "q4": ["d1"]}
        ev = {"q1": [{"acceptable_docids": ["d1"], "primary": True},
                     {"acceptable_docids": ["d2"]}],
              "q2": [{"acceptable_docids": ["d1"], "primary": True},
                     {"acceptable_docids": ["d2"]}],
              "q3": [],  # skipped, counted
              "q4": ["d1"]}
        m = evaluate_evidence(run, ev, ks=(10,))
        # q1 complete; q2 half (d2 missing); q4 complete; q3 skipped
        self.assertAlmostEqual(m["EvidenceRecall@10"], (1.0 + 0.5 + 1.0) / 3)
        self.assertEqual(m["CER@10"], 2/3)
        self.assertEqual(m["queries"], 3)
        self.assertEqual(m["skipped_empty"], 1)
        # PPR only over q1, q2 (exactly one primary); both have d1 in top-10
        self.assertEqual(m["PPR@10"], 1.0)
        self.assertEqual(m["ppr_queries"], 2)

class TestTokenizeAndAgent(unittest.TestCase):
    def test_raw(self):
        self.assertIn("تهران", raw_tokenize("تهران، ایران!"))
    def test_rishe_normalizes_arabic_yeh(self):
        tok = RisheTokenizer()
        if tok.available:
            self.assertTrue(any("کتاب" in t for t in tok("كتاب‌هاي من")))

class TestEvaluateRunCli(unittest.TestCase):
    def test_loads_trec_json_and_bom(self):
        module = evaluate_run_cli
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

class TestEvaluateEvidenceCli(unittest.TestCase):
    # Synthetic fixtures only; real pilot numbers are checked by running
    # the CLI on results/evidence-insurance-pilot-v0.3.jsonl.
    EVIDENCE_JSONL = (
        '{"qid": "q1", "query": "synthetic", "evidence_slots": ['
        '{"role": "coverage", "acceptable_docids": ["a", "a_alt"],'
        ' "primary": false},'
        '{"role": "exclusion", "acceptable_docids": ["b"],'
        ' "primary": true}]}\n'
        '{"qid": "q2", "evidence_slots": ['
        '{"role": "limit", "acceptable_docids": ["c"], "primary": true}]}\n'
        '{"qid": "q3", "evidence_slots": []}\n'
    )

    def _write(self, tmp, name, text):
        path = Path(tmp) / name
        path.write_text(text, encoding="utf-8-sig")
        return path

    def test_loads_pilot_jsonl_and_json_forms(self):
        module = evaluate_evidence_cli
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = self._write(tmp, "evidence.jsonl", self.EVIDENCE_JSONL)
            evidence = module.load_evidence(jsonl)
            self.assertEqual(sorted(evidence), ["q1", "q2", "q3"])
            self.assertEqual(evidence["q3"], [])
            wrapped = self._write(
                tmp, "evidence.json",
                '{"evidence": {"q1": [{"acceptable_docids": ["a"],'
                ' "primary": true}]}}')
            self.assertEqual(
                module.load_evidence(wrapped),
                {"q1": [{"acceptable_docids": ["a"], "primary": True}]})
            bare = self._write(tmp, "bare.json", '{"q1": [["a", "a_alt"], "b"]}')
            self.assertEqual(module.load_evidence(bare),
                             {"q1": [["a", "a_alt"], "b"]})

    def test_malformed_evidence_errors(self):
        module = evaluate_evidence_cli
        bad_files = {
            "no_qid.jsonl": '{"evidence_slots": [{"acceptable_docids": ["a"]}]}\n',
            "no_slots.jsonl": '{"qid": "q1"}\n',
            "empty_docids.jsonl":
                '{"qid": "q1", "evidence_slots": [{"acceptable_docids": []}]}\n',
            "two_primary.jsonl":
                '{"qid": "q1", "evidence_slots": ['
                '{"acceptable_docids": ["a"], "primary": true},'
                '{"acceptable_docids": ["b"], "primary": true}]}\n',
            "duplicate.jsonl":
                '{"qid": "q1", "evidence_slots": [{"acceptable_docids": ["a"]}]}\n'
                '{"qid": "q1", "evidence_slots": [{"acceptable_docids": ["b"]}]}\n',
            "not_json.jsonl": "this is not json\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in bad_files.items():
                with self.assertRaises(ValueError, msg=name):
                    module.load_evidence(self._write(tmp, name, text))

    def test_evaluate_files_metrics_missing_and_duplicates(self):
        module = evaluate_evidence_cli
        with tempfile.TemporaryDirectory() as tmp:
            evidence = self._write(tmp, "evidence.jsonl", self.EVIDENCE_JSONL)
            # q1 complete via alternative a_alt (duplicate b must not eat
            # a top-k slot); q2 missing from run scores 0; q3 skipped.
            run = self._write(tmp, "run.json",
                              '{"q1": ["b", "b", "a_alt", "x", "y", "z"]}')
            report = module.evaluate_files(evidence, [run], ks=(5,),
                                           resamples=100)
            self.assertEqual(report["queries"], 2)
            self.assertEqual(report["skipped_empty"], 1)
            self.assertEqual(report["ppr_queries"], 2)
            system = report["systems"]["run.json"]
            self.assertEqual(system["missing_queries"], 1)
            self.assertEqual(system["metrics"]["CER@5"], 0.5)
            self.assertEqual(system["metrics"]["EvidenceRecall@5"], 0.5)
            self.assertEqual(system["metrics"]["PPR@5"], 0.5)
            self.assertIn("CER@5", system["ci95"])

    def test_paired_comparison_and_trec_run(self):
        module = evaluate_evidence_cli
        with tempfile.TemporaryDirectory() as tmp:
            evidence = self._write(tmp, "evidence.jsonl", self.EVIDENCE_JSONL)
            good = self._write(tmp, "good.trec",
                               "q1 Q0 a 1 10 run\nq1 Q0 b 2 9 run\n"
                               "q2 Q0 c 1 10 run\n")
            bad = self._write(tmp, "bad.json", '{"q1": ["x"], "q2": ["x"]}')
            report = module.evaluate_files(evidence, [good, bad], ks=(5, 10),
                                           resamples=100)
            self.assertEqual(report["systems"]["good.trec"]["metrics"]["CER@5"], 1.0)
            self.assertEqual(report["systems"]["bad.json"]["metrics"]["CER@5"], 0.0)
            comparison = report["comparisons"][0]
            self.assertEqual(comparison["CER@5"]["mean_delta"], 1.0)
            self.assertEqual(comparison["CER@5"]["queries"], 2)
            self.assertIn("EvidenceRecall@10", comparison)

    def test_baseline_container_expands_systems(self):
        module = evaluate_evidence_cli
        with tempfile.TemporaryDirectory() as tmp:
            container = self._write(
                tmp, "baselines.json",
                '{"runs": {"sys_a": {"q1": ["a", "b"]},'
                ' "sys_b": {"q1": ["x"]}}, "metrics": {}}')
            systems = module.load_runs(container)
            self.assertEqual([name for name, _ in systems],
                             ["baselines.json:sys_a", "baselines.json:sys_b"])
            self.assertEqual(systems[0][1], {"q1": ["a", "b"]})

    def test_parse_ks(self):
        module = evaluate_evidence_cli
        self.assertEqual(module._parse_ks("5,10"), (5, 10))
        self.assertEqual(module._parse_ks("10,5,10"), (10, 5))
        for raw in ("", "0", "-5", "five"):
            with self.assertRaises(Exception, msg=raw):
                module._parse_ks(raw)

    def test_main_json_output_and_error_exit(self):
        module = evaluate_evidence_cli
        with tempfile.TemporaryDirectory() as tmp:
            evidence = self._write(tmp, "evidence.jsonl", self.EVIDENCE_JSONL)
            run = self._write(tmp, "run.json", '{"q1": ["a", "b"], "q2": ["c"]}')
            self.assertEqual(
                module.main([str(evidence), str(run), "--json",
                             "--resamples", "50"]), 0)
            self.assertEqual(
                module.main([str(evidence), str(Path(tmp) / "missing.json")]), 2)

class TestFaithfulness(unittest.TestCase):
    docs = {"d1": "تهران پایتخت ایران است و در شمال کشور قرار دارد."}

    def test_supported_and_unsupported_claims(self):
        supported = score_answer("تهران پایتخت ایران است [d1].", self.docs)
        unsupported = score_answer("اصفهان در جنوب روسیه قرار دارد [d1].", self.docs)
        self.assertEqual(supported["faithfulness"], 1.0)
        self.assertEqual(unsupported["faithfulness"], 0.0)
        self.assertGreater(supported["mean_support"], unsupported["mean_support"])

    def test_invalid_citation_is_reported(self):
        result = score_answer("تهران پایتخت ایران است [missing].", self.docs)
        self.assertEqual(result["invalid_citations"], ["missing"])
        self.assertEqual(result["citation_coverage"], 1.0)

    def test_no_evidence_is_unsupported(self):
        result = score_answer("تهران پایتخت ایران است.", {})
        self.assertEqual(result["faithfulness"], 0.0)
        self.assertEqual(result["citation_coverage"], 0.0)

    def test_paragraph_citation_propagates_to_sentences(self):
        # generators often cite once at paragraph end; every sentence in
        # the paragraph must inherit that citation for coverage/support.
        answer = "تهران پایتخت ایران است. این شهر در شمال کشور قرار دارد [d1]."
        result = score_answer(answer, self.docs)
        self.assertEqual(result["citation_coverage"], 1.0)
        self.assertTrue(all(c["citations"] == ["d1"] for c in result["claims"]))
        self.assertGreaterEqual(result["claims"][0]["support"], 0.6)

    def test_bare_citation_line_is_not_a_claim(self):
        # generators often put citations on their own line; that is not a
        # claim and must not enter the faithfulness denominator.
        result = score_answer("تهران پایتخت ایران است.\n\n[d1]", self.docs)
        self.assertEqual(result["claim_count"], 1)
        self.assertEqual(result["claims"][0]["citations"], ["d1"])

    def test_aggregate_answers(self):
        result = evaluate_answers(
            {"q1": "تهران پایتخت ایران است [d1]."},
            {"q1": self.docs},
        )
        self.assertEqual(result["answers"], 1)
        self.assertEqual(result["faithfulness"], 1.0)

    def test_load_answers_jsonl_and_json(self):
        module = evaluate_answers_cli
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            jsonl = tmp / "answers.jsonl"
            jsonl.write_text(
                '{"query_id":"q1","answer":"تهران پایتخت ایران است [d1].",'
                '"retrieved_docids":["d1"]}\n'
                '{"query_id":"q2","answer":"پاسخ"}\n',
                encoding="utf-8-sig",
            )
            answers, retrieved = module.load_answers(jsonl)
            self.assertEqual(answers["q1"], "تهران پایتخت ایران است [d1].")
            self.assertEqual(retrieved["q1"], ["d1"])
            json_file = tmp / "answers.json"
            json_file.write_text('{"q3": {"answer": "متن", "retrieved_docids": ["d2"]}}', encoding="utf-8")
            answers, retrieved = module.load_answers(json_file)
            self.assertEqual(answers, {"q3": "متن"})
            self.assertEqual(retrieved, {"q3": ["d2"]})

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


class TestInsuranceCorpusChunker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        path = (Path(__file__).resolve().parent.parent / "scripts"
                / "download_insurance_corpus.py")
        spec = importlib.util.spec_from_file_location("download_insurance_corpus", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.mod = mod

    def test_html_to_lines_strips_footer_and_chrome(self):
        html = ("<nav>منو</nav><p>متن یک</p><script>var x=1;</script>"
                "<p>متن دو</p><p>ویرایش ظاهر</p><p>پایان</p>")
        self.assertEqual(self.mod.html_to_lines(html), ["متن یک", "متن دو"])

    def test_chunk_articles_ordinals_and_chapters(self):
        long = "متن آزمایشی این ماده که باید بلند باشد تا از حداقل طول گذر کند و ثبت شود"
        lines = [
            "آیین‌نامه آزمون",
            "مصوب ۱۳۶۶ " + long,
            "فصل اول شرایط",
            "ماده ۱- موضوع",
            long,
            "ماده ۲- سقف",
            long,
            "فصل دوم استثنائات",
            "ماده ۳- استثنا",
            long,
        ]
        passages = self.mod.chunk_articles(lines, "آیین‌نامه آزمون")
        self.assertEqual(len(passages), 4)  # preamble + 3 articles
        self.assertEqual(passages[0]["title"], "آیین‌نامه آزمون - مقدمه")
        self.assertIn("مصوب", passages[0]["text"])
        self.assertIn("فصل اول", passages[1]["title"])
        self.assertIn("فصل دوم", passages[3]["title"])
        self.assertEqual(passages[1]["text"], long)

    def test_chunk_articles_duplicate_printed_numbers(self):
        long = "متن آزمایشی این ماده که باید بلند باشد تا از حداقل طول گذر کند و ثبت شود"
        dup = self.mod.chunk_articles(
            ["ماده ۳- اول", long, "ماده ۳- دوم", long], "آیین‌نامه")
        self.assertEqual(len(dup), 2)
        self.assertIn("ماده ۳ - دوم", dup[1]["title"])

    def test_chunk_articles_annex_and_junk(self):
        long = "متن آزمایشی این ماده که باید بلند باشد تا از حداقل طول گذر کند و ثبت شود"
        passages = self.mod.chunk_articles(
            ["ماده ۱- موضوع", long,
             "مجموعه شرایط (A)", long,          # annex section start
             "جدول شماره ۱/۱– نرخ", long,        # rate-table section start
             "منابع", "لینک کوتاه"],             # junk -> dropped
            "آیین‌نامه")
        self.assertEqual(len(passages), 3)
        self.assertIn("مجموعه شرایط (A)", passages[1]["title"])
        self.assertIn("جدول شماره", passages[2]["title"])
