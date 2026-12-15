"""Write the labelling file: real chunks from the selected corpus, ready to fill in.

Deterministic on purpose: the same corpus always picks the same chunks, in the same
order, so a score taken in December is comparable with one taken in January. Nothing is
labelled here. Every entities and relationships list is written empty, because a label
that a program invented would measure the program, not the model.

The fifteen are spread over every filing type and section the corpus holds, skipping the
chunks that cannot state a relationship (too short, or boilerplate the pipeline already
answers with an empty record without a call).

Run:  python evals/make_labels.py
      python evals/make_labels.py --count 15 --out evals/labels-15.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import boilerplate_rule, metadata_block, word_count
from app.extraction.extract_prompts import MIN_WORDS

DEFAULT_CHUNKS = REPO_ROOT / "data" / "extraction_phase" / "chunks.jsonl"
DEFAULT_OUT = REPO_ROOT / "evals" / "labels-15.jsonl"


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which chunks file to read, where the labels go, and how many to take."""
    parser = argparse.ArgumentParser(description="Write the labelling file from the corpus.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS), help="the selected chunks")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="the labels file to write")
    parser.add_argument("--count", type=int, default=15, help="how many chunks (default: 15)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing labels file, losing any labels in it")
    return parser.parse_args(argv)


def load_chunks(path: Path) -> List[Dict[str, Any]]:
    """Every selected chunk, with the line number when one will not parse."""
    if not path.exists():
        raise SystemExit("No selected chunks at " + str(path) + ".\n"
                         "Run python app/extraction/01_select_chunks.py first.")
    chunks = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit("Line " + str(number) + " of " + str(path)
                                 + " is not valid JSON: " + str(error)) from None
            if isinstance(chunk, dict):
                chunks.append(chunk)
    return chunks


def labelable(chunk: Dict[str, Any]) -> bool:
    """Whether this chunk is worth a person's time: real text that can state a relation.

    A chunk under the pre-flight word floor, or one the boilerplate rules already settle,
    gets an empty record without a model call, so there is nothing in it to label.
    """
    text = str(chunk.get("text") or "")
    if not text.strip():
        return False
    if word_count(text) < MIN_WORDS:
        return False
    return boilerplate_rule(text) == ""


def bucket_of(chunk: Dict[str, Any]) -> Tuple[str, str]:
    """The filing type and section a chunk belongs to, which is how the sample spreads."""
    return str(chunk.get("form") or "unknown"), str(chunk.get("item_id") or "unknown")


def buckets(chunks: List[Dict[str, Any]]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Every chunk under its type and section, each bucket in a stable order."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for chunk in chunks:
        if not labelable(chunk):
            continue
        grouped.setdefault(bucket_of(chunk), []).append(chunk)
    for key in grouped:
        grouped[key].sort(key=chunk_order)
    return grouped


def chunk_order(chunk: Dict[str, Any]) -> str:
    """Sort key inside a bucket: the chunk id, so the order never depends on file order."""
    return str(chunk.get("chunk_id") or "")


def pick(grouped: Dict[Tuple[str, str], List[Dict[str, Any]]], count: int) -> List[Dict[str, Any]]:
    """Round robin over the buckets, so every type and section is represented first.

    One from each bucket before any bucket gets a second, which is what makes the sample
    stratified rather than whatever the first filings happened to contain.
    """
    keys = sorted(grouped)
    picked: List[Dict[str, Any]] = []
    depth = 0
    while len(picked) < count:
        added = 0
        for key in keys:
            rows = grouped[key]
            if depth >= len(rows):
                continue
            picked.append(rows[depth])
            added = added + 1
            if len(picked) >= count:
                break
        if added == 0:
            break
        depth = depth + 1
    return picked


def label_line(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """One line of the labels file: the metadata filled, the text to read, the facts empty."""
    return {"metadata": metadata_block(chunk), "text": str(chunk.get("text") or ""),
            "entities": [], "relationships": []}


def write_labels(path: Path, lines: List[Dict[str, Any]]) -> None:
    """Write the labels file, one JSON object per line, nothing else in it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")


def summarise(path: Path, lines: List[Dict[str, Any]]) -> None:
    """What was written, so the sample can be checked at a glance."""
    forms: Dict[str, int] = {}
    sections: Dict[str, int] = {}
    for line in lines:
        meta = line["metadata"]
        form = str(meta.get("filing_type") or "unknown")
        section = str(meta.get("section") or "unknown")
        forms[form] = forms.get(form, 0) + 1
        sections[section] = sections.get(section, 0) + 1
    print("")
    print("Wrote " + str(len(lines)) + " chunks to " + str(path))
    for form in sorted(forms):
        print("  " + form.ljust(10) + str(forms[form]) + " chunks")
    print("  sections: " + ", ".join(sorted(sections)))
    print("")
    print("Fill in entities and relationships for each line, then run:")
    print("  python evals/score.py")


def main(argv: List[str] = None) -> int:
    """Pick the chunks and write the labels file, refusing to overwrite typed labels."""
    args = parse_args(argv)
    out = Path(args.out)
    if out.exists() and not args.force:
        print(str(out) + " already exists.")
        print("It may hold labels you typed. Move it aside or pass --force to overwrite it.")
        return 1
    grouped = buckets(load_chunks(Path(args.chunks)))
    if not grouped:
        print("No chunk in " + str(args.chunks) + " is worth labelling.")
        return 1
    picked = pick(grouped, max(1, args.count))
    lines = []
    for chunk in picked:
        lines.append(label_line(chunk))
    write_labels(out, lines)
    summarise(out, lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
