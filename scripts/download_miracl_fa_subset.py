#!/usr/bin/env python3
"""Build a pooled MIRACL-fa dev subset.

Downloads real MIRACL-fa dev topics + qrels, then streams the 5 fa corpus
shards keeping (a) every judged doc (positive or negative) and
(b) a reservoir sample of DISTRACTORS unjudged docs (seed 42).

This is NOT full-corpus MIRACL: metrics on this subset are inflated vs
the ~200k-doc corpus and must never be compared to leaderboard numbers.
"""
import gzip, io, json, random, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DISTRACTORS = 5000
BASE = "https://huggingface.co/datasets"
TOPICS = f"{BASE}/miracl/miracl/resolve/main/miracl-v1.0-fa/topics/topics.miracl-v1.0-fa-dev.tsv"
QRELS = f"{BASE}/miracl/miracl/resolve/main/miracl-v1.0-fa/qrels/qrels.miracl-v1.0-fa-dev.tsv"
SHARDS = [f"{BASE}/miracl/miracl-corpus/resolve/main/miracl-corpus-v1.0-fa/docs-{i}.jsonl.gz"
          for i in range(5)]

def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url) as r:
        return r.read().decode("utf-8")

def main() -> None:
    DATA.mkdir(exist_ok=True)
    topics_raw, qrels_raw = fetch_text(TOPICS), fetch_text(QRELS)
    (DATA / "topics-fa-dev.tsv").write_text(topics_raw, encoding="utf-8")
    (DATA / "qrels-fa-dev.tsv").write_text(qrels_raw, encoding="utf-8")
    judged = set()
    for line in qrels_raw.strip().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            judged.add(parts[2])
    print(f"topics lines={len(topics_raw.strip().splitlines())} judged docs={len(judged)}")

    rng = random.Random(42)
    kept, reservoir, seen, unjudged = {}, [], 0, 0
    for url in SHARDS:
        print("streaming", url.rsplit("/", 1)[-1], flush=True)
        with urllib.request.urlopen(url) as resp:
            with gzip.GzipFile(fileobj=resp) as gz:
                for line in io.TextIOWrapper(gz, encoding="utf-8"):
                    doc = json.loads(line)
                    seen += 1
                    if doc["docid"] in judged:
                        kept[doc["docid"]] = doc
                    else:
                        # reservoir sampling over unjudged docs only
                        unjudged += 1
                        if len(reservoir) < DISTRACTORS:
                            reservoir.append(doc)
                        else:
                            j = rng.randint(0, unjudged - 1)
                            if j < DISTRACTORS:
                                reservoir[j] = doc
        print(f"  seen={seen} judged kept={len(kept)}", flush=True)

    docs = list(kept.values()) + reservoir
    rng.shuffle(docs)
    with open(DATA / "corpus-subset.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    manifest = {
        "source": "MIRACL-fa dev (miracl/miracl + miracl/miracl-corpus, HF, apache-2.0)",
        "subset_type": "pooled: all judged docs + reservoir-sampled distractors (seed 42)",
        "full_corpus_docs_streamed": seen,
        "judged_docs_kept": len(kept),
        "judged_docs_missing": len(judged) - len(kept),
        "distractors": len(reservoir),
        "subset_docs": len(docs),
        "warning": "NOT full-corpus MIRACL; metrics inflated, not leaderboard-comparable.",
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    sys.exit(main())
