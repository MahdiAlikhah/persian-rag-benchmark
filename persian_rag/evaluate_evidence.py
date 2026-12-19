"""Evaluate ranking files against multi-evidence annotations (v0.4).

Evidence inputs (slot-based; see docs/V0.3-MULTI-EVIDENCE.md):
- JSONL, one record per query, as in
  results/evidence-insurance-pilot-v0.3.jsonl:
    {"qid": "q1", "evidence_slots": [
        {"role": "coverage", "acceptable_docids": ["d1", "d1_alt"],
         "primary": false},
        {"role": "exclusion", "acceptable_docids": ["d2"],
         "primary": true}]}
  Extra record fields (query, notes, annotator, ...) are ignored.
- JSON: {"q1": [slot, ...], ...} or {"evidence": {"q1": [slot, ...]}}
  (the MIRACL pilot file results/evidence-pilot-v0.3.json uses the
  latter). A slot may also be a bare docid string or a list of
  alternative docids, matching persian_rag.metrics.

Run inputs are the same as persian-rag-eval: TREC
(query_id Q0 doc_id rank score run_name) or JSON rankings
{"query_id": ["doc_id", ...]}. The baseline container written by
scripts/run_insurance_pilot.py ({"runs": {"system": {qid: [...]}}})
is also accepted and expands to one system per entry.

Reports CER@k, EvidenceRecall@k, NearComplete@k and PPR@k with 95%
bootstrap CIs. With two or more runs it also adds paired CER@k /
EvidenceRecall@k comparisons (delta, bootstrap CI, sign-flip p).
Queries in the evidence file but missing from a run score 0 and are
counted as missing_queries; evidence records with no slots are
skipped and counted, never scored.

Example:
  persian-rag-evidence results/evidence-insurance-pilot-v0.3.jsonl \\
      results/insurance-baseline-runs-v0.3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate_run import load_run
from .metrics import (
    bootstrap_ci,
    cer_at_k,
    evaluate_evidence,
    evidence_recall_at_k,
    near_complete_at_k,
    paired_bootstrap,
    primary_passage_recall_at_k,
)

METRIC_FNS = (
    ("CER", cer_at_k),
    ("EvidenceRecall", evidence_recall_at_k),
    ("NearComplete", near_complete_at_k),
)


def _validate_slots(slots, where: str) -> list:
    if not isinstance(slots, list):
        raise ValueError(f"{where}: evidence_slots must be a list")
    primaries = 0
    for index, slot in enumerate(slots, 1):
        slot_where = f"{where} slot {index}"
        if isinstance(slot, str):
            if not slot:
                raise ValueError(f"{slot_where}: docid must not be empty")
            continue
        if isinstance(slot, dict):
            docids = slot.get("acceptable_docids") or slot.get("docids")
            if slot.get("primary"):
                primaries += 1
        elif isinstance(slot, list):
            docids = slot
        else:
            raise ValueError(
                f"{slot_where}: slot must be a docid, a list of docids, "
                "or an object with acceptable_docids")
        if (not isinstance(docids, list) or not docids
                or not all(isinstance(d, str) and d for d in docids)):
            raise ValueError(
                f"{slot_where}: acceptable_docids must be a non-empty "
                "list of docid strings")
    if primaries > 1:
        raise ValueError(
            f"{where}: {primaries} slots flagged primary; "
            "exactly one primary slot is allowed")
    return slots


def load_evidence(path: Path) -> dict[str, list]:
    """Load evidence annotations as {qid: [slot, ...]}.

    Records with an empty slot list are kept (evaluate_evidence skips
    and counts them); structurally malformed records raise ValueError
    naming the file and line/query.
    """
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"{path}: evidence file is empty")
    evidence: dict[str, list] = {}

    def add(qid, slots, where: str) -> None:
        if not isinstance(qid, str) or not qid:
            raise ValueError(f"{where}: qid must be a non-empty string")
        if qid in evidence:
            raise ValueError(f"{where}: duplicate qid {qid!r}")
        evidence[qid] = _validate_slots(slots, where)

    if text.startswith("{") and _is_json_document(text):
        data = json.loads(text)
        # A one-record JSONL file is also a valid JSON document; the
        # record keys distinguish it from the {qid: [slots]} mapping.
        if isinstance(data, dict) and not (
                "evidence_slots" in data or "qid" in data
                or "query_id" in data):
            mapping = data.get("evidence", data)
            if not isinstance(mapping, dict):
                raise ValueError(f"{path}: JSON evidence must be an object")
            for qid, slots in mapping.items():
                add(str(qid), slots, f"{path} query {qid!r}")
            if not evidence:
                raise ValueError(f"{path}: no evidence records found")
            return evidence

    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{line_no}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: invalid JSON") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{where}: evidence record must be an object")
        qid = record.get("qid", record.get("query_id"))
        if qid is None:
            raise ValueError(f"{where}: record needs a qid")
        if "evidence_slots" not in record:
            raise ValueError(f"{where}: record needs evidence_slots")
        add(str(qid), record["evidence_slots"], where)
    if not evidence:
        raise ValueError(f"{path}: no evidence records found")
    return evidence


def _is_json_document(text: str) -> bool:
    """True if the whole file is one JSON value (vs JSONL records)."""
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return True


def load_runs(path: Path) -> list[tuple[str, dict[str, list[str]]]]:
    """Load one run file as [(system_name, run), ...].

    Plain TREC/JSON runs give one system named after the file. The
    insurance-pilot baseline container ({"runs": {system: run}})
    expands to one system per entry, named "file:system".
    """
    text = path.read_text(encoding="utf-8-sig").strip()
    if text.startswith("{") and _is_json_document(text):
        data = json.loads(text)
        runs = data.get("runs") if isinstance(data, dict) else None
        if isinstance(runs, dict) and runs and all(
                isinstance(run, dict) for run in runs.values()):
            systems = []
            for name, run in runs.items():
                for qid, docids in run.items():
                    if (not isinstance(docids, list)
                            or not all(isinstance(d, str) for d in docids)):
                        raise ValueError(
                            f"{path}: runs[{name!r}][{qid!r}] must be a "
                            "list of docid strings")
                systems.append((f"{path.name}:{name}",
                                {str(q): d for q, d in run.items()}))
            return systems
    return [(path.name, load_run(path))]


def per_query_evidence_scores(run: dict[str, list[str]], evidence: dict,
                              ks: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """Per-query evidence metric values; PPR only where a primary exists."""
    scores: dict[str, dict[str, float]] = {}
    for qid, slots in evidence.items():
        if not slots:
            continue
        ranked = run.get(qid, [])
        entry: dict[str, float] = {}
        for k in ks:
            for name, fn in METRIC_FNS:
                entry[f"{name}@{k}"] = fn(ranked, slots, k)
            try:
                entry[f"PPR@{k}"] = primary_passage_recall_at_k(
                    ranked, slots, k)
            except ValueError:
                pass  # no primary slot annotated; PPR not defined
        scores[qid] = entry
    return scores


def evaluate_files(evidence_path: Path, run_paths: list[Path],
                   ks: tuple[int, ...] = (5, 10),
                   resamples: int = 2000, seed: int = 42) -> dict:
    evidence = load_evidence(evidence_path)
    systems: dict[str, dict] = {}
    scores_by_system: dict[str, dict[str, dict[str, float]]] = {}
    for path in run_paths:
        for name, run in load_runs(path):
            unique = name
            suffix = 2
            while unique in systems:
                unique = f"{name}#{suffix}"
                suffix += 1
            metrics = evaluate_evidence(run, evidence, ks)
            per_query = per_query_evidence_scores(run, evidence, ks)
            scores_by_system[unique] = per_query
            cis = {}
            for metric in metrics:
                if "@" not in metric:
                    continue
                values = [s[metric] for s in per_query.values()
                          if metric in s]
                if values:
                    cis[metric] = bootstrap_ci(
                        values, n_resamples=resamples, seed=seed)
            systems[unique] = {
                "metrics": metrics,
                "ci95": cis,
                "missing_queries": sum(
                    1 for qid, slots in evidence.items()
                    if slots and qid not in run),
            }

    comparisons = []
    names = list(scores_by_system)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            comparison = {"left": left, "right": right}
            for k in ks:
                for metric in (f"CER@{k}", f"EvidenceRecall@{k}"):
                    comparison[metric] = paired_bootstrap(
                        scores_by_system[left], scores_by_system[right],
                        metric=metric, n_resamples=resamples, seed=seed)
            comparisons.append(comparison)

    first = next(iter(systems.values()), {"metrics": {}})
    return {
        "evidence": str(evidence_path),
        "ks": list(ks),
        "queries": first["metrics"].get("queries", 0),
        "skipped_empty": first["metrics"].get("skipped_empty", 0),
        "ppr_queries": first["metrics"].get("ppr_queries", 0),
        "systems": systems,
        "comparisons": comparisons,
    }


def print_report(report: dict) -> None:
    print(f"queries: {report['queries']} "
          f"(skipped_empty: {report['skipped_empty']}, "
          f"ppr_queries: {report['ppr_queries']})")
    for name, result in report["systems"].items():
        metrics = result["metrics"]
        print(f"\n{name}  (missing_queries: {result['missing_queries']})")
        for k in report["ks"]:
            for metric in (f"CER@{k}", f"EvidenceRecall@{k}",
                           f"NearComplete@{k}", f"PPR@{k}"):
                if metric not in metrics:
                    continue
                low, high = result["ci95"][metric]
                print(f"  {metric:18s} {metrics[metric]:.4f}  "
                      f"95% CI [{low:.4f}, {high:.4f}]")
    for comparison in report["comparisons"]:
        for metric, delta in comparison.items():
            if metric in ("left", "right"):
                continue
            print(f"\n{comparison['left']} - {comparison['right']}  {metric} "
                  f"delta={delta['mean_delta']:+.4f}  "
                  f"95% CI [{delta['ci_low']:+.4f}, {delta['ci_high']:+.4f}]  "
                  f"p={delta['p_value']:.4f}  queries={delta['queries']}")


def _parse_ks(raw: str) -> tuple[int, ...]:
    try:
        ks = tuple(dict.fromkeys(int(part) for part in raw.split(",")))
    except ValueError:
        raise argparse.ArgumentTypeError(
            "--ks must be comma-separated positive integers, e.g. 5,10")
    if not ks or any(k <= 0 for k in ks):
        raise argparse.ArgumentTypeError(
            "--ks must be comma-separated positive integers, e.g. 5,10")
    return ks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path,
                        help="evidence JSONL (pilot schema) or JSON")
    parser.add_argument("runs", nargs="+", type=Path,
                        help="TREC/JSON run file(s); two or more adds "
                             "paired comparisons")
    parser.add_argument("--ks", type=_parse_ks, default=(5, 10),
                        help="comma-separated cutoffs (default 5,10)")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true",
                        help="print machine-readable JSON instead of text")
    args = parser.parse_args(argv)
    if args.resamples < 1:
        parser.error("--resamples must be positive")
    try:
        report = evaluate_files(args.evidence, args.runs, args.ks,
                                args.resamples, args.seed)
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
