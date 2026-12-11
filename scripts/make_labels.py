"""Build the 15-chunk labelling template from her chunk file.

Nothing is guessed and nothing is scored: every gold list starts empty and
every chunk starts with reviewed: false, so the scorer ignores it until she
marks it reviewed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.extraction_benchmark import identity


def load_chunks(path):
    chunks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            chunks.append(json.loads(line))
    return chunks


def by_chunk_id(chunk):
    return str(chunk["chunk_id"])


def group_key(chunk):
    # Same form, same table flag and same section are the same kind of reading.
    return (str(chunk.get("form")), bool(chunk.get("is_table")),
            str(chunk.get("item_id")))


def spread(chunks, count):
    # Round-robin across the kinds so the sample covers her real mix.
    groups = {}
    for chunk in sorted(chunks, key=by_chunk_id):
        groups.setdefault(group_key(chunk), []).append(chunk)
    picked = []
    keys = sorted(groups)
    while keys and len(picked) < count:
        for key in list(keys):
            group = groups[key]
            if not group:
                keys.remove(key)
                continue
            picked.append(group.pop(0))
            if len(picked) >= count:
                break
    return picked


def entry(chunk):
    return {
        "reviewed": False,
        "source_hash": identity(chunk["text"]),
        "form": chunk.get("form"),
        "ticker": chunk.get("ticker"),
        "accession": chunk.get("accession"),
        "item_id": chunk.get("item_id"),
        "est_tokens": chunk.get("est_tokens"),
        "text": chunk["text"],
        "entities": [],
        "relationships": [],
        "name_groups": [],
    }


def main():
    parser = argparse.ArgumentParser(description="Write the labelling template.")
    parser.add_argument("--chunks", default="data/chunks/chunks.jsonl")
    parser.add_argument("--out", default="reports/labels-15.json")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--chunks-out", default=None,
                        help="also write the picked chunks here, so the eval set is fixed")
    parser.add_argument("--manifest", default=None,
                        help="also write a small manifest describing the fixed set")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    if not chunks:
        raise SystemExit("no chunks found in " + args.chunks)
    picked = spread(chunks, args.count)
    template = {chunk["chunk_id"]: entry(chunk) for chunk in picked}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(template, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")

    if args.chunks_out is not None:
        target = Path(args.chunks_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for chunk in picked:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    if args.manifest is not None:
        digest = hashlib.sha256(
            "".join(entry_key + "\n" for entry_key in sorted(template)).encode("utf-8")
        ).hexdigest()
        manifest = {
            "count": len(picked),
            "selection": "round-robin over form, table flag and item id, chunk id order inside each group",
            "chunk_ids_sha256": digest,
            "chunks_file": args.chunks,
            "labels_file": args.out,
            "chunks_out": args.chunks_out,
        }
        where = Path(args.manifest)
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    forms = {}
    tables = 0
    tokens = []
    for chunk in picked:
        forms[str(chunk.get("form"))] = forms.get(str(chunk.get("form")), 0) + 1
        tables += int(bool(chunk.get("is_table")))
        tokens.append(int(chunk.get("est_tokens") or 0))
    mix = ", ".join(name + " " + str(count) for name, count in sorted(forms.items()))
    print("wrote " + str(out) + " with " + str(len(picked)) + " chunks")
    print("mix: " + mix + "; table chunks: " + str(tables)
          + "; tokens per chunk: " + str(min(tokens)) + " to " + str(max(tokens)))
    print("every chunk starts with reviewed: false, so nothing is scored yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())

