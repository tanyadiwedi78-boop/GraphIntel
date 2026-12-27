"""Build the corpus the public demo searches: filings in, chunks and vectors out.

This is the only script that touches SEC EDGAR for the public app. It downloads one
10-K per company in configs/companies.json plus Apple's FY2022 10-K (the filing the
twenty questions were written against), cuts them with the repo's own parser and
chunker, embeds every chunk with a small local model, and writes three files into
app_public/corpus/ that are committed to the repo:

    chunks.jsonl   one line per chunk, the same shape stage 02 writes
    vectors.npy    one float32 row per chunk, in the same order as chunks.jsonl
    manifest.json  every filing that went in, its SEC URL, and the build settings

Nothing here needs a model API key. The embedding model runs on the CPU.

Run:  python scripts/build_public_corpus.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from app.corpus.chunking import DEFAULT_TOKEN_LIMIT, chunk_section, chunking_fingerprint
from app.corpus.edgar import EdgarClient, EdgarError, FilingMeta, save_filing
from app.corpus.filling_parser import PARSER_VERSION, load_chunking_version, load_section_rules
from app.corpus.filling_parser import parse_filing

COMPANIES_PATH = REPO_ROOT / "configs" / "companies.json"
SECTION_RULES_PATH = REPO_ROOT / "configs" / "filling_sections.yaml"
OUTPUT_DIR = REPO_ROOT / "app_public" / "corpus"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Intel's 10-K does not survive the parser: every block lands in Item 16, so it is left out.
# Apple comes in through its FY2022 10-K only, the filing the twenty questions were written against.
SKIP_TICKERS = ("INTC", "AAPL")

# One extra filing, because the twenty-question set was written against it.
EXTRA_FILINGS = (
    {"ticker": "AAPL", "form": "10-K", "period": "2022-09-24"},
)


def read_json(path: Path) -> Any:
    """Read one JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_companies(path: Path) -> List[Dict[str, str]]:
    """The company list from configs/companies.json, checked for the fields we need."""
    config = read_json(path)
    companies = config.get("companies")
    if not isinstance(companies, list) or not companies:
        raise SystemExit(str(path) + " has no companies list")
    for company in companies:
        for field in ("name", "ticker", "cik"):
            if not company.get(field):
                raise SystemExit(str(path) + " has a company without " + field)
    return companies


def rows_from_submissions(recent: Dict[str, Any]) -> List[Dict[str, str]]:
    """The submissions 'recent' arrays as one row per filing."""
    accessions = recent.get("accessionNumber", [])
    rows = []
    for position in range(len(accessions)):
        rows.append({
            "accession": recent["accessionNumber"][position],
            "form": recent["form"][position],
            "filed": recent["filingDate"][position],
            "period": recent["reportDate"][position],
            "document": recent["primaryDocument"][position],
        })
    return rows


def find_filing(rows: List[Dict[str, str]], form: str,
                period: Optional[str]) -> Optional[Dict[str, str]]:
    """The newest filing of one form, or the one for a given period date."""
    found = []
    for row in rows:
        if row["form"] != form:
            continue
        if period is not None and row["period"] != period:
            continue
        found.append(row)
    if not found:
        return None
    newest = found[0]
    for row in found:
        if row["filed"] > newest["filed"]:
            newest = row
    return newest


def filing_meta(row: Dict[str, str], company: Dict[str, str]) -> FilingMeta:
    """One chosen row as the metadata the downloader and the chunker both need."""
    return FilingMeta(cik=company["cik"], ticker=company["ticker"], form=row["form"],
                      accession=row["accession"], filed=row["filed"],
                      period=row["period"], primary_document=row["document"])


def download_one(client: EdgarClient, row: Dict[str, str], company: Dict[str, str],
                 build_dir: Path) -> Tuple[Path, FilingMeta]:
    """Download one filing and save it with the sidecar the chunker reads."""
    meta = filing_meta(row, company)
    text = client.download(meta)
    path = save_filing(build_dir, meta, text)
    return path, meta


def chunk_one(path: Path, meta: FilingMeta, rules: Any, chunk_version: str,
              chunk_config: str, token_limit: int) -> List[Dict[str, Any]]:
    """One saved filing as a list of chunk dictionaries."""
    raw_bytes = path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    parsed = parse_filing(text, meta.suffix, meta.form, rules)
    chunks = []
    for section in parsed.sections:
        for chunk in chunk_section(parsed.blocks_in(section), cik=meta.cik,
                                   ticker=meta.ticker, form=meta.form,
                                   accession=meta.accession, filed=meta.filed,
                                   period=meta.period, item_id=section.item_id,
                                   sectioned=parsed.sectioned,
                                   source_sha256=source_sha256,
                                   chunk_version=chunk_version,
                                   chunk_config=chunk_config,
                                   token_limit=token_limit):
            chunks.append(chunk.to_dict())
    return chunks


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def embed_texts(texts: List[str]) -> "np.ndarray":
    """One normalised vector per text, from the small local model."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    vectors = model.encode(texts, batch_size=32, convert_to_numpy=True,
                           normalize_embeddings=True, show_progress_bar=True)
    return vectors.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the committed demo corpus.")
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/graphintel-public-build"),
                        help="where the downloaded filings are kept (not committed)")
    parser.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT)
    parser.add_argument("--skip-embeddings", action="store_true",
                        help="write chunks and the manifest only")
    args = parser.parse_args()

    user_agent = os.environ.get("EDGAR_USER_AGENT", "").strip()
    if "@" not in user_agent:
        print("PROBLEM: set EDGAR_USER_AGENT to your name and email, as SEC asks.")
        return 1

    companies = read_companies(COMPANIES_PATH)
    rules = load_section_rules(SECTION_RULES_PATH)
    chunk_version = load_chunking_version(SECTION_RULES_PATH)
    chunk_config = chunking_fingerprint(chunk_version=chunk_version,
                                        parser_version=PARSER_VERSION,
                                        token_limit=args.token_limit,
                                        section_rules=rules)

    all_chunks: List[Dict[str, Any]] = []
    filing_rows: List[Dict[str, Any]] = []
    args.build_dir.mkdir(parents=True, exist_ok=True)

    with EdgarClient(user_agent) as client:
        for company in companies:
            if company["ticker"] in SKIP_TICKERS:
                print("skipping " + company["ticker"] + " (see SKIP_TICKERS)")
                continue
            print("reading " + company["ticker"] + " submissions")
            payload = client.recent_submissions(company["cik"])
            rows = rows_from_submissions(payload)
            chosen = find_filing(rows, "10-K", None)
            if chosen is None:
                print("  no 10-K in the recent window, skipped")
                continue
            path, meta = download_one(client, chosen, company, args.build_dir)
            chunks = chunk_one(path, meta, rules, chunk_version, chunk_config,
                               args.token_limit)
            print("  " + meta.filed + " " + meta.form + " -> " + str(len(chunks)) + " chunks")
            all_chunks.extend(chunks)
            filing_rows.append({"ticker": company["ticker"], "company": company["name"],
                                "form": meta.form, "accession": meta.accession,
                                "filed": meta.filed, "period": meta.period,
                                "url": meta.url, "chunks": len(chunks)})

        for extra in EXTRA_FILINGS:
            company = None
            for candidate in companies:
                if candidate["ticker"] == extra["ticker"]:
                    company = candidate
            if company is None:
                print("extra filing skipped, " + extra["ticker"] + " is not in companies.json")
                continue
            print("reading " + company["ticker"] + " submissions for " + extra["period"])
            payload = client.recent_submissions(company["cik"])
            rows = rows_from_submissions(payload)
            chosen = find_filing(rows, extra["form"], extra["period"])
            if chosen is None:
                print("  that filing is not in the recent window, skipped")
                continue
            path, meta = download_one(client, chosen, company, args.build_dir)
            chunks = chunk_one(path, meta, rules, chunk_version, chunk_config,
                               args.token_limit)
            print("  " + meta.filed + " " + meta.form + " -> " + str(len(chunks)) + " chunks")
            all_chunks.extend(chunks)
            filing_rows.append({"ticker": company["ticker"], "company": company["name"],
                                "form": meta.form, "accession": meta.accession,
                                "filed": meta.filed, "period": meta.period,
                                "url": meta.url, "chunks": len(chunks)})

    if not all_chunks:
        print("PROBLEM: no chunks were built")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT_DIR / "chunks.jsonl", all_chunks)
    print("wrote " + str(len(all_chunks)) + " chunks to " + str(OUTPUT_DIR / "chunks.jsonl"))

    vectors_written = 0
    if not args.skip_embeddings:
        texts = []
        for chunk in all_chunks:
            texts.append(chunk["text"])
        vectors = embed_texts(texts)
        np.save(OUTPUT_DIR / "vectors.npy", vectors)
        vectors_written = int(vectors.shape[0])
        print("wrote " + str(vectors_written) + " vectors of " + str(vectors.shape[1]))

    total_tokens = 0
    table_chunks = 0
    for chunk in all_chunks:
        total_tokens = total_tokens + int(chunk["est_tokens"])
        if chunk["is_table"]:
            table_chunks = table_chunks + 1

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "token_limit": args.token_limit,
        "chunk_version": chunk_version,
        "parser_version": PARSER_VERSION,
        "chunk_config": chunk_config,
        "filings": filing_rows,
        "totals": {"filings": len(filing_rows), "chunks": len(all_chunks),
                   "table_chunks": table_chunks, "est_tokens": total_tokens,
                   "vectors": vectors_written},
    }
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                              encoding="utf-8")
    print("manifest written: " + str(len(filing_rows)) + " filings, "
          + str(len(all_chunks)) + " chunks, " + str(total_tokens) + " estimated tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
