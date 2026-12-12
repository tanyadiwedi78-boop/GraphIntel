"""Stage 02: parse the downloaded filings and cut them into chunks.

Reuses the tested filing parser and structure-aware chunker: a 10-K is split by
Item section, tables keep their headers and units, and every chunk carries its
source offsets and hash. Writes chunks.jsonl, the shape stage 03 reads.

Run:  python pipeline/02_chunk_filings.py
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.corpus.chunking import DEFAULT_TOKEN_LIMIT, chunk_section, chunking_fingerprint
from app.corpus.edgar import load_saved_filings
from app.corpus.filling_parser import (PARSER_VERSION, load_chunking_version,
                                       load_section_rules, parse_filing)
from pipeline import support

MANIFEST_PATH = support.DATA_DIR / "corpus_manifest.json"
FILINGS_DIR = support.DATA_DIR / "filings"
CHUNKS_PATH = support.DATA_DIR / "chunks" / "chunks.jsonl"
SUMMARY_PATH = support.DATA_DIR / "chunks" / "chunk_summary.json"
SECTION_RULES_PATH = support.REPO_ROOT / "configs" / "filling_sections.yaml"


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """One flag only: the estimated token limit per chunk."""
    parser = argparse.ArgumentParser(
        description="Parse the downloaded filings and write chunks.jsonl.")
    parser.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT,
                        help="estimated tokens per chunk (default: " + str(DEFAULT_TOKEN_LIMIT) + ")")
    return parser.parse_args(argv)


def chunk_one_filing(path: Path, meta: Any, rules: Any, chunk_version: str,
                     chunk_config: str, token_limit: int) -> Tuple[List[dict], Dict[str, Any]]:
    """One saved filing as chunk dictionaries, plus the line the summary prints for it."""
    raw_bytes = path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    parsed = parse_filing(text, meta.suffix, meta.form, rules)
    chunks: List[dict] = []
    table_chunks = 0
    oversized = 0
    for section in parsed.sections:
        for chunk in chunk_section(parsed.blocks_in(section), cik=meta.cik, ticker=meta.ticker,
                                   form=meta.form, accession=meta.accession, filed=meta.filed,
                                   period=meta.period, item_id=section.item_id,
                                   sectioned=parsed.sectioned, source_sha256=source_sha256,
                                   chunk_version=chunk_version, chunk_config=chunk_config,
                                   token_limit=token_limit):
            chunks.append(chunk.to_dict())
            if chunk.is_table:
                table_chunks = table_chunks + 1
            if chunk.oversized:
                oversized = oversized + 1
    filing_row = {"ticker": meta.ticker, "form": meta.form, "accession": meta.accession,
                  "filed": meta.filed, "sections": len(parsed.sections),
                  "sectioned": parsed.sectioned, "chunks": len(chunks),
                  "table_chunks": table_chunks, "oversized_chunks": oversized}
    return chunks, filing_row


def manifest_accessions(manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The accessions the corpus chose, keyed so saved files outside the manifest are skipped."""
    wanted = {}
    for record in manifest["filings"]:
        wanted[record["accession"]] = record
    return wanted


def print_summary(summary: Dict[str, Any]) -> None:
    """One line per filing, then the totals a reader checks before spending quota."""
    support.show_step("02", "chunks")
    for row in summary["filings"]:
        sectioned = "whole document"
        if row["sectioned"]:
            sectioned = str(row["sections"]) + " sections"
        print("  " + row["ticker"].ljust(5) + row["form"].ljust(5) + row["filed"].ljust(12)
              + str(row["chunks"]).rjust(5) + " chunks  (" + sectioned + ", "
              + str(row["table_chunks"]) + " table chunks)")
    totals = summary["totals"]
    support.show_row("chunks written", totals["chunks"])
    support.show_row("table chunks", totals["table_chunks"])
    support.show_row("oversized chunks kept whole", totals["oversized_chunks"])
    support.show_row("estimated tokens in the corpus", totals["estimated_tokens"])
    support.show_row("chunks file", support.repo_path(CHUNKS_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(MANIFEST_PATH, "python pipeline/01_fetch_filings.py")
    manifest = support.read_json(MANIFEST_PATH)
    rules = load_section_rules(SECTION_RULES_PATH)
    chunk_version = load_chunking_version(SECTION_RULES_PATH)
    chunk_config = chunking_fingerprint(chunk_version=chunk_version, parser_version=PARSER_VERSION,
                                        token_limit=args.token_limit, section_rules=rules)
    wanted = manifest_accessions(manifest)
    filings = load_saved_filings(FILINGS_DIR)
    if not filings:
        print("No saved filings under " + str(FILINGS_DIR) + ".")
        print("Run python pipeline/01_fetch_filings.py first.")
        return 1

    chunks: List[dict] = []
    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    found = set()
    for path, meta in filings:
        if meta.accession not in wanted:
            continue
        filing_chunks, filing_row = chunk_one_filing(path, meta, rules, chunk_version,
                                                     chunk_config, args.token_limit)
        for chunk in filing_chunks:
            if chunk["chunk_id"] in seen_ids:
                print("Duplicate chunk id " + chunk["chunk_id"] + "; nothing was written.")
                return 1
            seen_ids.add(chunk["chunk_id"])
            chunks.append(chunk)
        rows.append(filing_row)
        found.add(meta.accession)

    missing = set(wanted) - found
    if missing:
        print("Warning: " + str(len(missing)) + " filing(s) in the manifest have no saved file.")
        print("Run python pipeline/01_fetch_filings.py again to download them.")

    estimated = 0
    tables = 0
    oversized = 0
    for chunk in chunks:
        estimated = estimated + int(chunk["est_tokens"])
        if chunk["is_table"]:
            tables = tables + 1
        if chunk["oversized"]:
            oversized = oversized + 1
    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "token_limit": args.token_limit,
        "parser_version": PARSER_VERSION,
        "chunk_version": chunk_version,
        "chunk_config": chunk_config,
        "filings": rows,
        "totals": {"filings": len(rows), "chunks": len(chunks), "table_chunks": tables,
                   "oversized_chunks": oversized, "estimated_tokens": estimated},
    }
    support.write_jsonl(CHUNKS_PATH, chunks)
    support.write_json(SUMMARY_PATH, summary)
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
