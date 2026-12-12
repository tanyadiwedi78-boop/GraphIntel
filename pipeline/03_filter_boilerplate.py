"""Stage 03: drop the chunks that carry no entities, before any model call.

A filing is mostly furniture: tables of contents, exhibit indexes, signature
pages, cover pages, page headers and the forward-looking-statements paragraph.
Sending those to a free-tier model spends quota to be told there is nothing
there. Every rule here is mechanical and conservative: a chunk is dropped only
when the whole chunk is furniture, and the reason is recorded per chunk so the
decision can be checked.

Run:  python pipeline/03_filter_boilerplate.py
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import support

CHUNKS_PATH = support.DATA_DIR / "chunks" / "chunks.jsonl"
KEPT_PATH = support.DATA_DIR / "chunks" / "chunks_kept.jsonl"
DROPPED_PATH = support.DATA_DIR / "chunks" / "chunks_dropped.jsonl"
REPORT_PATH = support.DATA_DIR / "chunks" / "filter_report.json"

TOC_LEADER_LINE = re.compile(r"(\.\s*){3,}\s*\d{1,4}\s*$")
PAGE_NUMBER_LINE = re.compile(r"^\s*(page\s*)?\d{1,3}\s*$", re.IGNORECASE)
TABLE_OF_CONTENTS_LINE = re.compile(r"^\s*table\s+of\s+conten\s*t\s*s\s*$", re.IGNORECASE)
EXHIBIT_NUMBER_LINE = re.compile(r"^\s*\d{1,2}\.\d{1,2}\b")
SENTENCE_END = re.compile(r"[.!?]")
SIGNATURE_PHRASE = "pursuant to the requirements of the securities exchange act"
FORWARD_LOOKING_LAW = "private securities litigation reform act"

MIN_TOC_LINES = 4
MIN_TOC_WORD_SHARE = 0.6
MIN_EXHIBIT_LINES = 6
MIN_EXHIBIT_SHARE = 0.3
MAX_SIGNATURE_WORDS = 200
MAX_FORWARD_LOOKING_WORDS = 450
MAX_FORWARD_LOOKING_FIGURES = 3
MAX_COVER_WORDS = 250
MAX_FURNITURE_WORDS = 30
MAX_FURNITURE_SENTENCE_WORDS = 8


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """One flag: how many dropped chunks the terminal lists."""
    parser = argparse.ArgumentParser(description="Drop boilerplate chunks before extraction.")
    parser.add_argument("--show", type=int, default=12,
                        help="how many dropped chunks to print (default: 12)")
    return parser.parse_args(argv)


def text_lines(text: str) -> List[str]:
    """The non-empty lines of a chunk, stripped."""
    lines = []
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def word_count(text: str) -> int:
    return len(text.split())


def longest_sentence_words(text: str) -> int:
    """The longest run of words between sentence ends, so a heading is easy to tell apart."""
    longest = 0
    current = 0
    for word in text.split():
        current = current + 1
        if SENTENCE_END.search(word):
            if current > longest:
                longest = current
            current = 0
    if current > longest:
        longest = current
    return longest


def figure_count(text: str) -> int:
    """How many money or percentage figures the text states."""
    return text.count("$") + text.count("%")


def table_of_contents(chunk: Dict[str, Any]) -> str:
    """A chunk whose words mostly sit on dotted leaders, page numbers or the words 'table of contents'.

    The share is measured in words, not lines: a real paragraph with a page number
    printed beside it must never be dropped for having two short lines.
    """
    lines = text_lines(chunk["text"])
    if len(lines) < MIN_TOC_LINES:
        return ""
    furniture_lines = 0
    furniture_words = 0
    total_words = 0
    for line in lines:
        words = len(line.split())
        total_words = total_words + words
        if TOC_LEADER_LINE.search(line):
            furniture_lines = furniture_lines + 1
            furniture_words = furniture_words + words
        elif PAGE_NUMBER_LINE.match(line):
            furniture_lines = furniture_lines + 1
            furniture_words = furniture_words + words
        elif TABLE_OF_CONTENTS_LINE.match(line):
            furniture_lines = furniture_lines + 1
            furniture_words = furniture_words + words
    if furniture_lines < MIN_TOC_LINES:
        return ""
    if total_words == 0:
        return ""
    if furniture_words / total_words < MIN_TOC_WORD_SHARE:
        return ""
    return "table of contents"


def exhibit_index(chunk: Dict[str, Any]) -> str:
    """The exhibits and schedules index, which is a list of filings rather than a statement."""
    if str(chunk.get("item_id")) == "15":
        return "exhibit index section"
    lowered = chunk["text"].lower()
    if "exhibit" not in lowered:
        return ""
    lines = text_lines(chunk["text"])
    numbered = 0
    for line in lines:
        if EXHIBIT_NUMBER_LINE.match(line):
            numbered = numbered + 1
    if numbered < MIN_EXHIBIT_LINES:
        return ""
    if numbered / max(1, len(lines)) < MIN_EXHIBIT_SHARE:
        return ""
    return "exhibit index table"


def signature_page(chunk: Dict[str, Any]) -> str:
    """A short chunk whose content is the signature block."""
    if word_count(chunk["text"]) > MAX_SIGNATURE_WORDS:
        return ""
    lowered = chunk["text"].lower()
    if "signatures" not in lowered:
        return ""
    if SIGNATURE_PHRASE not in lowered:
        return ""
    return "signature page"


def forward_looking_paragraph(chunk: Dict[str, Any]) -> str:
    """The safe-harbor paragraph: no figures of its own, so nothing to extract."""
    if word_count(chunk["text"]) > MAX_FORWARD_LOOKING_WORDS:
        return ""
    lowered = chunk["text"].lower()
    if FORWARD_LOOKING_LAW not in lowered:
        return ""
    if "forward-looking statements" not in lowered:
        return ""
    if figure_count(chunk["text"]) > MAX_FORWARD_LOOKING_FIGURES:
        return ""
    return "forward-looking statements paragraph"


def cover_page(chunk: Dict[str, Any]) -> str:
    """The filing's cover block, which names the form and the address rather than the business."""
    if word_count(chunk["text"]) > MAX_COVER_WORDS:
        return ""
    lowered = chunk["text"].lower()
    if "washington, d.c. 20549" in lowered:
        return "cover page"
    if "commission file number" in lowered:
        return "cover page"
    return ""


def page_furniture(chunk: Dict[str, Any]) -> str:
    """A heading with nothing under it, such as 'ITEM 4. MINE SAFETY DISCLOSURES: Not Applicable'."""
    if word_count(chunk["text"]) > MAX_FURNITURE_WORDS:
        return ""
    if longest_sentence_words(chunk["text"]) > MAX_FURNITURE_SENTENCE_WORDS:
        return ""
    return "page furniture or heading only"


def rules() -> List[Tuple[str, Callable[[Dict[str, Any]], str]]]:
    """Every rule, in the order they are tried; the first match is the recorded reason."""
    return [("table of contents", table_of_contents),
            ("exhibit index", exhibit_index),
            ("signature page", signature_page),
            ("forward-looking statements", forward_looking_paragraph),
            ("cover page", cover_page),
            ("page furniture", page_furniture)]


def drop_reason(chunk: Dict[str, Any]) -> str:
    """The first rule that matches, or an empty string when the chunk is kept."""
    for name, rule in rules():
        reason = rule(chunk)
        if reason:
            return reason
    return ""


def split_chunks(chunks: List[dict]) -> Tuple[List[dict], List[dict]]:
    """The chunks worth sending, and the dropped ones with the reason attached."""
    kept: List[dict] = []
    dropped: List[dict] = []
    for chunk in chunks:
        reason = drop_reason(chunk)
        if not reason:
            kept.append(chunk)
            continue
        record = {"chunk_id": chunk["chunk_id"], "reason": reason,
                  "ticker": chunk.get("ticker"), "form": chunk.get("form"),
                  "item_id": chunk.get("item_id"),
                  "words": word_count(chunk["text"]),
                  "est_tokens": chunk.get("est_tokens"),
                  "preview": " ".join(chunk["text"].split())[:160]}
        dropped.append(record)
    return kept, dropped


def build_report(chunks: List[dict], kept: List[dict], dropped: List[dict]) -> Dict[str, Any]:
    """Totals, the token saving, and the count per rule so a rule can be judged on its own."""
    tokens_in = sum_tokens(chunks)
    tokens_kept = sum_tokens(kept)
    by_reason: Dict[str, Dict[str, int]] = {}
    for row in dropped:
        reason = row["reason"]
        entry = by_reason.setdefault(reason, {"chunks": 0, "tokens": 0})
        entry["chunks"] = entry["chunks"] + 1
        entry["tokens"] = entry["tokens"] + token_of(row)
    rows = []
    for reason in sorted(by_reason):
        rows.append({"reason": reason, "chunks": by_reason[reason]["chunks"],
                     "tokens": by_reason[reason]["tokens"]})
    saved_share = None
    if tokens_in > 0:
        saved_share = round((tokens_in - tokens_kept) / tokens_in, 4)
    return {"stage": "03_filter_boilerplate",
            "built_at": datetime.now(timezone.utc).isoformat(),
            "chunks_in": len(chunks), "chunks_kept": len(kept),
            "chunks_dropped": len(dropped),
            "tokens_in": tokens_in, "tokens_kept": tokens_kept,
            "tokens_dropped": tokens_in - tokens_kept,
            "token_saving_share": saved_share,
            "by_reason": rows, "dropped": dropped,
            "basis": "estimated tokens per chunk from the chunker, the same 4-characters-per-token "
                     "basis the run report uses; a saved estimate, not a billed count",
            "note": "a rule drops a chunk only when the whole chunk is furniture; a chunk that mixes "
                    "boilerplate with a statement is kept, and the empty-answer rate in stage 08 shows "
                    "what the filter missed"}


def sum_tokens(chunks: List[dict]) -> int:
    total = 0
    for chunk in chunks:
        value = chunk.get("est_tokens")
        if isinstance(value, int):
            total = total + value
    return total


def token_of(row: Dict[str, Any]) -> int:
    value = row.get("est_tokens")
    if isinstance(value, int):
        return value
    return 0


def print_report(report: Dict[str, Any], show: int) -> None:
    """The saving first, then the rules, then a few dropped chunks to check."""
    support.show_step("03", "boilerplate filter")
    support.show_row("chunks in", report["chunks_in"])
    support.show_row("chunks kept", report["chunks_kept"])
    support.show_row("chunks dropped", report["chunks_dropped"])
    support.show_row("estimated tokens saved", str(report["tokens_dropped"]) + " of "
                     + str(report["tokens_in"]) + " (" + str(report["token_saving_share"]) + ")")
    for row in report["by_reason"]:
        print("    " + str(row["chunks"]).rjust(4) + " chunks  " + str(row["tokens"]).rjust(7)
              + " tokens  " + row["reason"])
    print("  dropped, for checking:")
    for row in report["dropped"][:show]:
        print("    " + row["ticker"].ljust(5) + row["form"].ljust(5) + row["reason"].ljust(34)
              + row["preview"][:80])
    support.show_row("kept chunks file", support.repo_path(KEPT_PATH))
    support.show_row("report", support.repo_path(REPORT_PATH))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    support.require_file(CHUNKS_PATH, "python pipeline/02_chunk_filings.py")
    chunks = support.read_jsonl(CHUNKS_PATH)
    if not chunks:
        print("chunks.jsonl holds no chunk. Run python pipeline/02_chunk_filings.py first.")
        return 1
    kept, dropped = split_chunks(chunks)
    if not kept:
        print("Every chunk was filtered out, which cannot be right. Nothing was written.")
        return 1
    report = build_report(chunks, kept, dropped)
    support.write_jsonl(KEPT_PATH, kept)
    support.write_jsonl(DROPPED_PATH, dropped)
    support.write_json(REPORT_PATH, report)
    print_report(report, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
