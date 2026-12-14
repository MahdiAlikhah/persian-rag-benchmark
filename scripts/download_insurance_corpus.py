#!/usr/bin/env python3
"""Download 20 Iranian insurance regulations (شورای عالی بیمه) as a
clause-structured corpus for v0.3 multi-evidence evaluation.

Source: bimebazar.com wiki transcriptions of the official regulations
(mirrors of the Central Insurance of Iran / Supreme Insurance Council texts).
Each page is fetched, stripped to body text, and chunked at ماده (article)
boundaries. One passage per article (+ a preamble passage per document).

Output: data/insurance-corpus.jsonl  {"docid", "title", "text"}
        data/insurance-manifest.json (sources, caveat, stats)

Known data caveat: the transcriptions contain digit-level typos (e.g.
"ماده ۳" printed twice in reg 21 where ۲ was meant, ۳۰ for ۲۰). Docids
therefore use ORDINAL article position (r21#005 = 5th article in doc),
never the printed article number; the printed label is kept in the title.

Run:  python scripts/download_insurance_corpus.py
"""
import json
import re
import time
import urllib.request
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://bimebazar.com/wiki/insurance-laws/"

# (slug, display name, branch, short key used in docids) - 20 documents
# across 9 branches, mirroring the corpus choice of arXiv:2612.15075
# (Persian insurance regulations, 9 branches). The mandatory third-party
# text is the law itself; the reg-35 wiki page is only a tariff table.
REGULATIONS = [
    ("regulation-no-21-fire-lightning-explosion", "آتش‌سوزی، صاعقه، انفجار", "fire", "r21"),
    ("regulation-no-53-vehicle-casco-terms", "بیمه بدنه وسایل نقلیه", "motor", "r53"),
    ("compulsory-third-party-vehicle-liability-law", "قانون بیمه اجباری شخص ثالث", "motor", "law35"),
    ("regulation-no-68-life-and-annuity-insurance", "بیمه‌های زندگی و مستمری", "life", "r68"),
    ("regulation-no-13-life-insurance", "بیمه‌های زندگی", "life", "r13"),
    ("regulation-no-74-health-insurance", "بیمه درمان", "health", "r74"),
    ("regulation-no-99-health-insurance", "بیمه‌های درمان", "health", "r99"),
    ("regulation-no-64-health-insurance-terms", "شرایط بیمه درمان", "health", "r64"),
    ("regulation-no-84-personal-accident-terms", "شرایط بیمه حوادث", "accident", "r84"),
    ("regulation-no-23-individual-accident-terms", "شرایط بیمه حوادث فردی", "accident", "r23"),
    ("regulation-no-67-driver-accident-insurance", "بیمه حوادث رانندگان", "accident", "r67"),
    ("regulation-no-37-general-conditions-of-doctors-professional", "مسئولیت مدنی پزشکان", "liability", "r37"),
    ("regulation-no-80-employer-liability-terms", "شرایط مسئولیت مدنی کارفرما", "liability", "r80"),
    ("regulation-no-98-employer-liability-to-employees", "مسئولیت مدنی کارفرما در قبال کارکنان", "liability", "r98"),
    ("regulation-no-79-cargo-insurance-terms", "شرایط بیمه باربری", "cargo", "r79"),
    ("regulation-no-36-general-cargo-insurance-terms-a-b-c", "شرایط عمومی بیمه باربری A B C", "cargo", "r36"),
    ("regulation-no-17-credit-insurance-authorization", "بیمه اعتباری", "credit", "r17"),
    ("regulation-no-51-group-credit-insurance-agreement", "بیمه اعتباری گروهی", "credit", "r51"),
    ("regulation-no-77-foreign-traveler-insurance", "بیمه مسافر خارجی", "travel", "r77"),
    ("regulation-no-62-cash-in-safe-terms", "شرایط بیمه پول در صندوق", "misc", "r62"),
]

# footer markers on bimebazar wiki pages; body text ends at the first one
FOOTER_MARKERS = ("ویرایش ظاهر", "پیشنهاد ویرایش", "اندازه متن")

BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "td"}
SKIP_TAGS = {"script", "style", "nav", "header", "footer", "form", "noscript", "button"}

ARTICLE_RE = re.compile(r"^\s*ماده\s*([۰-۹0-9][۰-۹0-9./]*)\s*[-–—:]?\s*(.*)$")
CHAPTER_RE = re.compile(r"^\s*فصل\s+(.+?)\s*$")


class _TextLines(HTMLParser):
    """Collect one text line per block element, skipping chrome."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._buf: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag == "br" and not self._skip:
            # bimebazar packs whole chapters into one <p> with <br> between
            # articles; <br> is the real line boundary
            self._flush()
        elif tag in BLOCK_TAGS and not self._skip:
            self._flush()

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag in BLOCK_TAGS and not self._skip:
            self._flush()

    def handle_data(self, data):
        if not self._skip:
            self._buf.append(data)

    def _flush(self):
        text = " ".join("".join(self._buf).split())
        self._buf = []
        if text:
            self.lines.append(text)


def html_to_lines(html: str) -> list[str]:
    parser = _TextLines()
    parser.feed(html)
    lines = [l.replace("پرش به محتوا", "").strip() for l in parser.lines]
    lines = [l for l in lines if l]
    for marker in FOOTER_MARKERS:
        idx = next((i for i, l in enumerate(lines) if marker in l), None)
        if idx is not None:
            lines = lines[:idx]
    return lines


# Annex/table sections have no ماده numbers: cargo A/B/C condition sets
# ("مجموعه شرایط (A)"), and life-insurance rate tables ("جدول شماره ۱/۱–").
# ponytail: tables are flat cell-per-line text; a table-aware node format
# is the upgrade path if evidence annotation needs structured tables.
ANNEX_RE = re.compile(
    r"^\s*(مجموعه شرایط\s+.+|پیوست[\s\u200c]*[-–—−].*|جدول\s*شماره.*)\s*$")
MIN_PASSAGE_CHARS = 30


def chunk_articles(lines: list[str], doc_title: str) -> list[dict]:
    """Split body lines into one passage per ماده (or annex section) plus a
    preamble passage.

    Docid uses ordinal position (r#NNN) because transcriptions contain
    printed-number typos; the printed label is kept in the title.
    """
    passages, chapter, current, buffer = [], "", None, []
    preamble: list[str] = []

    def flush():
        nonlocal current, buffer
        if current is not None and buffer:
            label, heading = current
            body = "\n".join(buffer).strip()
            if len(body) < MIN_PASSAGE_CHARS:
                buffer = []
                return  # junk heading ("منابع", stray crumbs)
            if label is None:  # annex section: heading IS the title
                title = f"{doc_title} - {heading}"
            else:
                title = f"{doc_title} - ماده {label}"
                if heading:
                    title += f" - {heading}"
            if chapter:
                title += f" (فصل {chapter})"
            passages.append({"title": title, "text": body})
        buffer = []

    for line in lines:
        m = ARTICLE_RE.match(line)
        if m:
            flush()
            current = (m.group(1), m.group(2).strip())
            continue
        m = ANNEX_RE.match(line)
        if m:  # cargo A/B/C annex sections have no ماده numbers
            flush()
            current = (None, m.group(1).strip())
            continue
        m = CHAPTER_RE.match(line)
        if m:
            flush()
            chapter = m.group(1).strip()
            current = None
            continue
        if current is None:
            preamble.append(line)
        else:
            buffer.append(line)
    flush()

    if preamble:
        body = "\n".join(preamble).strip()
        if len(body) >= MIN_PASSAGE_CHARS:
            passages.insert(0, {
                "title": f"{doc_title} - مقدمه",
                "text": body,
            })
    return passages


def fetch(url: str) -> str:
    """Fetch with a cookie jar: bimebazar 307-redirects a URL to itself
    once (bot-check handshake) and serves 200 on the cookieed retry."""
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 "
                      "Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
        "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
    })
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(CookieJar()))
    with opener.open(req, timeout=60) as r:
        return r.read().decode("utf-8")


def main():
    corpus_path = ROOT / "data/insurance-corpus.jsonl"
    all_docs, seen_docids, total_passages = {}, set(), 0

    with open(corpus_path, "w", encoding="utf-8") as out:
        for slug, name, branch, doc_key in REGULATIONS:
            url = BASE + slug + "/"
            html = fetch(url)
            lines = html_to_lines(html)
            doc_title = next((l for l in lines
                              if "آیین‌نامه" in l or "قانون" in l), slug)
            doc_title = (doc_title.replace(" - ویکی بیمه", "")
                         .replace(" ویکی بیمه", "").strip())
            body_start = lines.index(doc_title) + 1 if doc_title in lines else 1
            passages = chunk_articles(lines[body_start:], doc_title)
            for i, p in enumerate(passages, 1):
                docid = f"{doc_key}#{i:03d}"
                assert docid not in seen_docids, f"duplicate docid {docid}"
                seen_docids.add(docid)
                out.write(json.dumps(
                    {"docid": docid, "title": p["title"], "text": p["text"],
                     "branch": branch, "source_url": url},
                    ensure_ascii=False) + "\n")
            all_docs[slug] = len(passages)
            total_passages += len(passages)
            print(f"{doc_key:>6} {name[:30]:32s} {len(passages):3d} passages")
            time.sleep(1)  # be polite

    manifest = {
        "corpus": "insurance-corpus.jsonl",
        "date": time.strftime("%Y-%m-%d"),
        "source": "bimebazar.com wiki transcriptions of Supreme Insurance "
                  "Council (Iran) regulations; official texts are public",
        "documents": len(REGULATIONS),
        "passages": total_passages,
        "branches": sorted({b for _, _, b, _ in REGULATIONS}),
        "per_document": all_docs,
        "chunking": "one passage per ماده (ordinal docid rN#NNN) + preamble",
        "caveat": ("transcriptions contain digit-level typos in printed "
                   "article numbers; docids are ordinal, printed labels are "
                   "in titles; verify against official PDFs before citing "
                   "article numbers"),
    }
    (ROOT / "data/insurance-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {total_passages} passages from {len(REGULATIONS)} "
          f"regulations to {corpus_path}")


if __name__ == "__main__":
    main()
