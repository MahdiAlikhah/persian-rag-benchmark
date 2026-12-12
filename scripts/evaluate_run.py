#!/usr/bin/env python3
"""Evaluate external Persian RAG ranking files against qrels.

Inputs:
- qrels: whitespace TSV with at least: query_id ignore doc_id grade
- run: either TREC format
    query_id Q0 doc_id rank score run_name
  or JSON: {"query_id": ["doc_id", ...], ...}

Example:
  python scripts/evaluate_run.py data/qrels-fa-dev.tsv myrun.trec baseline.trec
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from persian_rag.metrics import bootstrap_ci, paired_bootstrap, per_query_scores, evaluate


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 4:
            raise ValueError(f"{path}:{line_no}: expected at least 4 columns")
        try:
            grade = int(parts[3])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: grade must be an integer") from exc
        qrels.setdefault(parts[0], {})[parts[2]] = grade
    return qrels


def load_run(path: Path) -> dict[str, list[str]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return {}
    if text.startswith("{"):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: JSON run must be an object")
        run: dict[str, list[str]] = {}
        for qid, docids in data.items():
            if not isinstance(docids, list) or not all(isinstance(d, str) for d in docids):
                raise ValueError(f"{path}: run[{qid!r}] must be a list of docid strings")
            run[str(qid)] = docids
        return run

    entries: dict[str, list[tuple[int, str]]] = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) < 3:
            raise ValueError(f"{path}:{line_no}: expected TREC columns")
        docid = parts[2]
        try:
            rank = int(parts[3]) if len(parts) > 3 else len(entries.get(parts[0], [])) + 1
        except ValueError:
            rank = len(entries.get(parts[0], [])) + 1
        entries.setdefault(parts[0], []).append((rank, docid))
    return {qid: [docid for _, docid in sorted(items)] for qid, items in entries.items()}


def evaluate_files(qrels_path: Path, run_paths: list[Path], resamples: int = 2000, seed: int = 42):
    qrels = load_qrels(qrels_path)
    systems = {}
    scores_by_system = {}
    for path in run_paths:
        run = load_run(path)
        metrics = evaluate(run, qrels)
        per_query = per_query_scores(run, qrels)
        scores_by_system[path.name] = per_query
        cis = {}
        for metric in ("nDCG@10", "Recall@100", "MRR"):
            cis[metric] = bootstrap_ci(
                [scores[metric] for scores in per_query.values()],
                n_resamples=resamples,
                seed=seed,
            )
        systems[path.name] = {"metrics": metrics, "ci95": cis}

    comparisons = []
    names = list(scores_by_system)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            comparisons.append({
                "left": left,
                "right": right,
                "nDCG@10": paired_bootstrap(
                    scores_by_system[left], scores_by_system[right],
                    n_resamples=resamples, seed=seed,
                ),
            })
    return {"qrels": str(qrels_path), "queries_with_relevant": systems[names[0]]["metrics"]["queries"] if names else 0,
            "systems": systems, "comparisons": comparisons}


def print_report(report: dict) -> None:
    print(f"queries: {report['queries_with_relevant']}")
    for name, result in report["systems"].items():
        m = result["metrics"]
        print(f"\n{name}")
        for metric in ("nDCG@10", "Recall@100", "MRR"):
            low, high = result["ci95"][metric]
            print(f"  {metric:11s} {m[metric]:.4f}  95% CI [{low:.4f}, {high:.4f}]")
    for comparison in report["comparisons"]:
        delta = comparison["nDCG@10"]
        print(f"\n{comparison['left']} - {comparison['right']}  nDCG@10 "
              f"delta={delta['mean_delta']:+.4f}  95% CI [{delta['ci_low']:+.4f}, {delta['ci_high']:+.4f}]  "
              f"p={delta['p_value']:.4f}  queries={delta['queries']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qrels", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON instead of text")
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    try:
        report = evaluate_files(args.qrels, args.runs, args.resamples, args.seed)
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
