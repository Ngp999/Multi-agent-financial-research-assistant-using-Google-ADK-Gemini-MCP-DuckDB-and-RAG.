import re, json, glob, os, sys
from bisect import bisect_right
from collections import Counter
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

FILINGS_DIR = "data/filings"
OUT_PATH = "data/chunks.jsonl"

# Narrative sections only (numbers live in DuckDB)
TARGET_ITEMS = {
    "1": "Business",
    "1A": "Risk Factors",
    "7": "MD&A",
    "7A": "Market Risk",
}
CHUNK_CHARS = 3000   # about 600-750 tokens
OVERLAP_CHARS = 400  # about 13%
MIN_SECTION_CHARS = 2000

HEADING_RE = re.compile(
    r"^[ \t]*item[ \t]+(\d{1,2}[abc]?)[ \t]*[\.\:\-–—]?[ \t]*(.{0,80})$",
    re.I | re.M,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_CHARS,
    chunk_overlap=OVERLAP_CHARS,
    separators=["\n\n", "\n", ". ", " ", ""],
    add_start_index=True,
)


def read_pages(path):
    reader = PdfReader(path)
    pages = [(p.extract_text() or "") for p in reader.pages]

    # find repeated headers/footers (digits normalised) and drop them
    counts = Counter()
    for t in pages:
        seen = {re.sub(r"\d+", "#", l.strip()) for l in t.splitlines() if l.strip()}
        counts.update(seen)
    threshold = max(3, int(0.3 * len(pages)))

    cleaned = []
    for t in pages:
        keep = []
        for l in t.splitlines():
            s = l.strip()
            key = re.sub(r"\d+", "#", s)
            if not s:
                keep.append("")
            elif re.fullmatch(r"\d+", s) or re.fullmatch(r"page \d+( of \d+)?", s, re.I):
                continue
            elif counts[key] >= threshold and len(s) < 90:
                continue
            else:
                keep.append(s)
        cleaned.append("\n".join(keep))
    return cleaned


def build_full_text(pages):
    full, starts = "", []
    for t in pages:
        starts.append(len(full))
        full += t + "\n\n"
    return full, starts


def page_of(offset, starts):
    return bisect_right(starts, offset)  # 1-based page number


def find_sections(full):
    matches = [(m.start(), m.group(1).upper()) for m in HEADING_RE.finditer(full)]
    sections = {}
    for i, (pos, item) in enumerate(matches):
        if item not in TARGET_ITEMS:
            continue
        end = matches[i + 1][0] if i + 1 < len(matches) else len(full)
        # table of contents entries give tiny sections, so keep the longest one
        if item not in sections or (end - pos) > (sections[item][1] - sections[item][0]):
            sections[item] = (pos, end)
    return {k: v for k, v in sections.items() if v[1] - v[0] >= MIN_SECTION_CHARS}


def parse_name(path):
    m = re.match(r"([A-Za-z]+)_FY(\d{4})", os.path.basename(path))
    if not m:
        sys.exit(f"Rename {path} to TICKER_FYYYYY_10K.pdf first (e.g. NVDA_FY2026_10K.pdf)")
    return m.group(1).upper(), int(m.group(2))


def main():
    files = sorted(glob.glob(f"{FILINGS_DIR}/*.pdf"))
    if not files:
        sys.exit(f"No PDFs found in {FILINGS_DIR}")
    total = 0
    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for path in files:
            ticker, fy = parse_name(path)
            pages = read_pages(path)
            full, starts = build_full_text(pages)
            sections = find_sections(full)

            if not sections:
                print(f"WARNING {ticker}: no sections detected, chunking whole document")
                sections = {"FULL": (0, len(full))}

            print(f"\n{ticker} FY{fy}: {len(pages)} pages, {len(full):,} chars")
            for item, (s, e) in sorted(sections.items()):
                label = TARGET_ITEMS.get(item, "Full document")
                docs = splitter.create_documents([full[s:e]])
                for n, d in enumerate(docs):
                    offset = s + d.metadata["start_index"]
                    rec = {
                        "id": f"{ticker}_FY{fy}_{item}_{n:04d}",
                        "text": re.sub(r"\s*\n\s*", " ", d.page_content).strip(),
                        "ticker": ticker,
                        "fiscal_year": fy,
                        "section": f"Item {item}" if item != "FULL" else "Full",
                        "section_name": label,
                        "page": page_of(offset, starts),
                        "source_file": os.path.basename(path),
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += len(docs)
                print(f"  Item {item:<3} {label:<14} {e - s:>8,} chars -> {len(docs):>4} chunks")
    print(f"\nTotal chunks: {total}  -> {OUT_PATH}")


if __name__ == "__main__":
    main()