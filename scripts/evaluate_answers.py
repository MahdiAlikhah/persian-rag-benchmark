#!/usr/bin/env python3
"""Evaluate generated Persian RAG answers for lexical faithfulness.

Answer files may be JSONL:
  {"query_id": "q1", "answer": "...", "retrieved_docids": ["d1", "d2"]}

or JSON:
  {"q1": "answer text"}
  {"q1": {"answer": "...", "retrieved_docids": ["d1"]}}

Pass --corpus corpus.jsonl to resolve docids to text and validate
citations. Corpus rows need docid plus text and/or title.
The score is deterministic token-overlap support, not LLM entailment:
a claim is supported when at least 60% of its content tokens appear in
its cited docs (or retrieved set when uncited).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from persian_rag.faithfulness import evaluate_answers, score_answer
from persian_rag.metrics import bootstrap_ci, paired_bootstrap
from persian_rag.tokenize import RisheTokenizer


def load_corpus(path: Path) -> dict[str, str]:
    docs: dict[str, str] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(row, dict) or "docid" not in row:
            raise ValueError(f"{path}:{line_no}: corpus row needs docid")
        text = " ".join(str(row.get(k, "")) for k in ("title", "text") if row.get(k))
        docs[str(row["docid"])] = text
    return docs


def _answer_record(qid: object, value: object):
    if isinstance(value, str):
        return str(qid), value, []
    if isinstance(value, dict):
        answer = value.get("answer")
        retrieved = value.get("retrieved_docids") or value.get("retrieved") or []
        if not isinstance(answer, str):
            raise ValueError(f"answer for {qid!r} must be a string")
        if not isinstance(retrieved, list) or not all(isinstance(d, str) for d in retrieved):
            raise ValueError(f"retrieved_docids for {qid!r} must be a list of strings")
        return str(qid), answer, retrieved
    raise ValueError(f"answer record for {qid!r} must be text or an object")


def load_answers(path: Path):
    text = path.read_text(encoding="utf-8-sig").strip()
    answers: dict[str, str] = {}
    retrieved: dict[str, list[str]] = {}
    if not text:
        return answers, retrieved
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        rows = [(qid, value) for qid, value in data.items()]
    else:
        rows = []
        for line_no, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected an answer object")
            rows.append((row.get("query_id") or row.get("qid") or row.get("id"), row))
    for qid, value in rows:
        if qid is None:
            raise ValueError(f"{path}: answer record is missing query_id")
        qid_str, answer, docids = _answer_record(qid, value)
        if qid_str in answers:
            raise ValueError(f"{path}: duplicate query_id {qid_str!r}")
        answers[qid_str] = answer
        retrieved[qid_str] = docids
    return answers, retrieved


def evaluate_answer_files(paths: list[Path], corpus: dict[str, str] | None, resamples: int, seed: int, details: bool):
    corpus = corpus or {}
    tokenizer = RisheTokenizer(lemmatize=True)
    systems = {}
    scores_by_system = {}
    for path in paths:
        answers, retrieved_ids = load_answers(path)
        retrieved_by_query = {
            qid: {docid: corpus.get(docid, "") for docid in docids}
            for qid, docids in retrieved_ids.items()
        }
        aggregate = evaluate_answers(answers, retrieved_by_query, tokenizer)
        per_query = aggregate.pop("per_query")
        faithfulness_scores = {
            qid: {"faithfulness": result["faithfulness"]} for qid, result in per_query.items()
        }
        scores_by_system[path.name] = faithfulness_scores
        aggregate["ci95"] = {
            metric: bootstrap_ci(
                [scores[metric] for scores in faithfulness_scores.values()],
                n_resamples=resamples, seed=seed,
            )
            for metric in ("faithfulness",)
        }
        systems[path.name] = aggregate
        if details:
            systems[path.name]["per_query"] = per_query
    comparisons = []
    names = list(scores_by_system)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            comparisons.append({
                "left": left, "right": right, "metric": "faithfulness",
                "delta": paired_bootstrap(
                    scores_by_system[left], scores_by_system[right],
                    metric="faithfulness", n_resamples=resamples, seed=seed,
                ),
            })
    return {"systems": systems, "comparisons": comparisons}


def print_report(report: dict) -> None:
    for name, result in report["systems"].items():
        low, high = result["ci95"]["faithfulness"]
        print(f"{name}: faithfulness={result['faithfulness']:.4f} "
              f"95% CI [{low:.4f}, {high:.4f}] mean_support={result['mean_support']:.4f} "
              f"citation_coverage={result['citation_coverage']:.4f} "
              f"invalid_citations={result['invalid_citations']} "
              f"answers={result['answers']} claims={result['claims']}")
    for comparison in report["comparisons"]:
        delta = comparison["delta"]
        print(f"{comparison['left']} - {comparison['right']} faithfulness "
              f"delta={delta['mean_delta']:+.4f} 95% CI [{delta['ci_low']:+.4f}, {delta['ci_high']:+.4f}] "
              f"p={delta['p_value']:.4f} queries={delta['queries']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", nargs="+", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--details", action="store_true", help="include per-query claim details in JSON output")
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    try:
        corpus = load_corpus(args.corpus) if args.corpus else {}
        report = evaluate_answer_files(args.answers, corpus, args.resamples, args.seed, args.details)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
