"""Accuracy on one run: precision, recall and F1, or the counts alone when unlabelled.

A run can say how much it produced. Whether it was right needs a person, so this reads
one run folder and does one of two honest things. With no labels file it prints only
what needs no judgement: how many records came back with no entity or no relationship,
entities and relationships per record, and how many evidence quotes are really in their
chunk. With a labels file it prints precision, recall and F1 for entities and for
relationships, type accuracy for both, and the evidence pass rate, each with a 95 percent
interval and the counts behind it. It never prints a ratio it cannot compute, and a row
left blank is never counted as wrong.

The labels file is the review sheet's format, not a second one. The rows come from
evals/review_sheet.py and are scored by evals/score_review.py, both imported here, so the
sheet a person fills and the arithmetic that reads it cannot drift apart. The one
addition is a type_verdict column beside the verdict, because a type can be wrong on an
item that is right, and only a person reading the chunk can say so.

Recall counts only what was labelled: a row left blank is not a miss, and the last line
says how many chunks the number rests on.

Run:  python app/extraction/accuracy.py --run data/runs/2026-12-26-night
      python app/extraction/accuracy.py --run data/runs/2026-12-26-night --make-labels
      python app/extraction/accuracy.py --run data/runs/2026-12-26-night --count 20
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import evidence_in_text  # noqa: E402
from evals import review_sheet, score_review  # noqa: E402
from evals.make_labels import buckets, load_chunks, pick  # noqa: E402

LABELS_NAME = "labels.csv"
TEXT_NAME = "labels-chunks.txt"
TYPE_COLUMN = "type_verdict"
BLOCK_WIDTH = 38
CORPUS_PATH = REPO_ROOT / "data" / "extraction_phase" / "chunks.jsonl"
Z_95 = 1.96
DEFAULT_COUNT = 10


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which run to read, and whether to write the labels file or score it."""
    parser = argparse.ArgumentParser(description="Precision, recall and F1 for one run.")
    parser.add_argument("--run", required=True,
                        help="the run folder step 02 wrote, for example data/runs/2026-12-26-night")
    parser.add_argument("--labels", default="",
                        help="the labels file (default: labels.csv inside the run folder)")
    parser.add_argument("--make-labels", action="store_true", dest="make_labels",
                        help="write the labels file to fill in, then stop")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                        help="how many chunks to label (default: 10)")
    parser.add_argument("--all", action="store_true",
                        help="label every chunk in the run, not just the first few")
    parser.add_argument("--force", action="store_true",
                        help="overwrite a labels file that already exists, losing its verdicts")
    parser.add_argument("--show", type=int, default=8,
                        help="how many wrong or missing rows to print (default: 8)")
    return parser.parse_args(argv)


def shown(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def use_run(value: str) -> Path:
    """The run folder as a path, resolved from the repository root when it is relative."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def run_chunks(run_dir: Path, records: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The chunks this run extracted: its own file when it wrote one, else the corpus rows.

    A run told to keep its files to itself writes chunks.jsonl into its own folder. An
    older run did not, so the corpus is read instead and cut down to the ids this run has
    a record for. Either way the text is the text the model saw, which is what a quote
    has to be checked against.
    """
    own = Path(run_dir) / "chunks.jsonl"
    if own.exists():
        return load_chunks(own)
    if not CORPUS_PATH.exists():
        return []
    wanted = set(records)
    return [chunk for chunk in load_chunks(CORPUS_PATH)
            if str(chunk.get("chunk_id") or "") in wanted]


def texts_of(chunks: List[Dict[str, Any]]) -> Dict[str, str]:
    """Every chunk's text by chunk id, so a quote can be looked for in its own chunk."""
    texts: Dict[str, str] = {}
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "")
        if chunk_id:
            texts[chunk_id] = str(chunk.get("text") or "")
    return texts


def count_key(item: Tuple[str, int]) -> Tuple[int, str]:
    """Sort a name and its count so the most common name comes last."""
    return (item[1], item[0])


def prompt_version(records: Dict[str, Dict[str, Any]]) -> str:
    """The prompt version most of these records carry, so a number is anchored to a prompt."""
    counts: Dict[str, int] = {}
    for record in records.values():
        metadata = record.get("metadata") or {}
        version = str(metadata.get("prompt_version") or "unknown")
        counts[version] = counts.get(version, 0) + 1
    if not counts:
        return "unknown"
    ordered = sorted(counts.items(), key=count_key)
    return ordered[-1][0]


def average(values: List[int]) -> float:
    """The mean of the counts, or zero when there are none."""
    if not values:
        return 0.0
    return float(sum(values)) / float(len(values))


def largest(values: List[int]) -> int:
    """The biggest count, or zero when there are none."""
    if not values:
        return 0
    return max(values)


def evidence_counts(records: Dict[str, Dict[str, Any]], texts: Dict[str, str]) -> Dict[str, int]:
    """How many relationship quotes are really in their chunk, and how many were checked.

    This is the pipeline's own rule, imported rather than rewritten: the words, their
    order and their case must match, with spacing and typography normalised on both
    sides. It answers whether the quote is in the chunk, not whether it supports the
    claim, which is the question only a person can answer.
    """
    counts = {"quotes": 0, "in_chunk": 0, "unchecked": 0}
    for chunk_id, record in records.items():
        text = texts.get(chunk_id, "")
        for relationship in record.get("relationships") or []:
            quote = str(relationship.get("evidence") or "")
            if not quote.strip():
                continue
            counts["quotes"] = counts["quotes"] + 1
            if not text:
                counts["unchecked"] = counts["unchecked"] + 1
            elif evidence_in_text(quote, text):
                counts["in_chunk"] = counts["in_chunk"] + 1
    return counts


def coverage(records: Dict[str, Dict[str, Any]], chunks: List[Dict[str, Any]],
             texts: Dict[str, str], skipped: int) -> Dict[str, Any]:
    """What a run can say about itself with nobody's judgement: the counts alone."""
    entities: List[int] = []
    relationships: List[int] = []
    no_entities = 0
    no_relationships = 0
    for record in records.values():
        found = len(record.get("entities") or [])
        edges = len(record.get("relationships") or [])
        entities.append(found)
        relationships.append(edges)
        if found == 0:
            no_entities = no_entities + 1
        if edges == 0:
            no_relationships = no_relationships + 1
    known = set(texts)
    if known:
        with_record = len([chunk_id for chunk_id in records if chunk_id in known])
        without_record = max(0, len(known) - with_record)
    else:
        with_record = len(records)
        without_record = 0
    return {"records": len(records), "chunks": len(known),
            "chunks_with_record": with_record, "chunks_without_record": without_record,
            "no_entities": no_entities, "no_relationships": no_relationships,
            "entities_total": sum(entities), "relationships_total": sum(relationships),
            "entities_mean": average(entities), "entities_max": largest(entities),
            "relationships_mean": average(relationships),
            "relationships_max": largest(relationships),
            "evidence": evidence_counts(records, texts),
            "skipped": skipped, "prompt_version": prompt_version(records)}


def print_coverage(run_dir: Path, counts: Dict[str, Any]) -> None:
    """The unlabelled block: how much came back, how much came back empty, quotes in place."""
    evidence = counts["evidence"]
    print("")
    print("Step: accuracy")
    print("")
    print("  " + "run folder".ljust(34) + shown(run_dir))
    print("  " + "prompt version".ljust(34) + str(counts["prompt_version"]))
    print("  " + "records".ljust(34) + str(counts["records"]))
    if counts["skipped"]:
        print("  " + "older records skipped".ljust(34) + str(counts["skipped"]))
    if counts["chunks"]:
        print("  " + "chunks in the run".ljust(34) + str(counts["chunks"]))
        print("  " + "chunks with no record".ljust(34) + str(counts["chunks_without_record"]))
    else:
        print("  " + "chunk text".ljust(34) + "not found, so quotes cannot be checked")
    print("  " + "records with no entities".ljust(34) + str(counts["no_entities"])
          + "  (" + score_review.shown(score_review.share(counts["no_entities"],
                                                          counts["records"])) + ")")
    print("  " + "records with no relationships".ljust(34) + str(counts["no_relationships"])
          + "  (" + score_review.shown(score_review.share(counts["no_relationships"],
                                                          counts["records"])) + ")")
    print("  " + "entities per record".ljust(34) + format(counts["entities_mean"], ".1f")
          + "   (max " + str(counts["entities_max"]) + ", "
          + str(counts["entities_total"]) + " in total)")
    print("  " + "relationships per record".ljust(34)
          + format(counts["relationships_mean"], ".1f")
          + "   (max " + str(counts["relationships_max"]) + ", "
          + str(counts["relationships_total"]) + " in total)")
    checked = evidence["in_chunk"] + evidence["unchecked"]
    print("  " + "evidence quotes in the chunk".ljust(34) + str(evidence["in_chunk"]) + "/"
          + str(checked) + " = "
          + score_review.shown(score_review.share(evidence["in_chunk"], checked))
          + "  (" + str(evidence["quotes"]) + " quotes, "
          + str(evidence["unchecked"]) + " unchecked)")


def print_unlabelled(labels_path: Path) -> None:
    """Say plainly that nothing is measured yet, and give the one command that changes it."""
    print("")
    print("  No labels file at " + shown(labels_path) + ", so precision, recall and F1")
    print("  are not measured. Nothing above is a guess; it is the counts alone.")
    print("")
    print("  Write the labels file, fill it in, then run this again:")
    print("    " + make_labels_command(labels_path))
    print("")


def make_labels_command(labels_path: Path) -> str:
    """The command that writes the labels file for this run, ready to paste."""
    return ("python app/extraction/accuracy.py --run " + shown(Path(labels_path).parent)
            + " --make-labels")


def label_columns() -> List[str]:
    """The sheet's columns with the type verdict beside the verdict it qualifies.

    Built from review_sheet.COLUMNS rather than typed out again, so a column added to
    the shared sheet appears here too and the two formats cannot drift apart.
    """
    columns = list(review_sheet.COLUMNS)
    columns.insert(columns.index("verdict") + 1, TYPE_COLUMN)
    return columns


def labels_instructions(labels_path: Path) -> List[str]:
    """The sheet's own instructions, plus the type column and the command that reads it."""
    lines = list(review_sheet.INSTRUCTIONS)
    lines.append("#")
    lines.append("# One column is added here: type_verdict. Put yes when the type on this row")
    lines.append("# is the right type for that entity or relationship, no when it is not, and")
    lines.append("# leave it blank when you are unsure. A blank is never counted, and a row")
    lines.append("# you judged wrong can still carry a type answer.")
    lines.append("#")
    lines.append("# For the run-level numbers, with intervals, run:")
    lines.append("#   python app/extraction/accuracy.py --run " + shown(Path(labels_path).parent))
    return lines


def sheet_rows(chunks: List[Dict[str, Any]],
               records: Dict[str, Dict[str, Any]]) -> List[Dict[str, str]]:
    """One row per extracted entity and relationship, plus the two rows for a miss."""
    rows: List[Dict[str, str]] = []
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "")
        record = records.get(chunk_id, {})
        rows.extend(review_sheet.entity_rows(chunk, record))
        rows.extend(review_sheet.relationship_rows(chunk, record))
    for row in rows:
        row[TYPE_COLUMN] = ""
    return rows


def write_labels(path: Path, rows: List[Dict[str, str]]) -> None:
    """The instructions, the header and one row per decision, in the sheet's own format."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    columns = label_columns()
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        for line in labels_instructions(Path(path)):
            handle.write(line + "\n")
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def summarise_labels(labels_path: Path, text_path: Path, chunks: List[Dict[str, Any]],
                     rows: List[Dict[str, str]]) -> None:
    """How many rows she has to judge, and what to do with them."""
    entities = len([row for row in rows if row["kind"] == "entity"])
    relationships = len([row for row in rows if row["kind"] == "relationship"])
    print("")
    print("Step: accuracy labels")
    print("")
    print("  " + "chunks to label".ljust(34) + str(len(chunks)))
    print("  " + "entity rows to judge".ljust(34) + str(entities))
    print("  " + "relationship rows to judge".ljust(34) + str(relationships))
    print("  " + "rows for anything missed".ljust(34) + str(len(chunks) * 2))
    print("  " + "rows in total".ljust(34) + str(len(rows)))
    if chunks:
        print("  " + "rows per chunk".ljust(34)
              + format(float(len(rows)) / float(len(chunks)), ".1f"))
    print("  " + "sheet".ljust(34) + shown(labels_path))
    print("  " + "chunk text".ljust(34) + shown(text_path))
    print("")
    print("  Open the sheet, put correct or wrong in verdict, yes or no in type_verdict,")
    print("  and fill in anything the model missed on the add- rows. About a minute per")
    print("  chunk. Then run:")
    print("    python app/extraction/accuracy.py --run " + shown(labels_path.parent))
    print("")


def make_labels(run_dir: Path, records: Dict[str, Dict[str, Any]], count: int,
                force: bool) -> int:
    """Write the labels file and its chunk text, refusing to overwrite typed verdicts."""
    labels_path = Path(run_dir) / LABELS_NAME
    text_path = Path(run_dir) / TEXT_NAME
    if labels_path.exists() and not force:
        print("")
        print("  A labels file already exists at " + shown(labels_path) + ".")
        print("  It may hold verdicts you typed, so nothing was overwritten.")
        print("  Add --force to start over, which loses them.")
        print("")
        return 1
    chunks = run_chunks(run_dir, records)
    extracted = [chunk for chunk in chunks
                 if str(chunk.get("chunk_id") or "") in records]
    if not extracted:
        print("")
        print("  No chunk in " + shown(run_dir) + " has a record, so there is nothing to label.")
        print("")
        return 1
    picked = pick(buckets(extracted), max(1, count))
    if not picked:
        print("")
        print("  None of the records in " + shown(run_dir) + " is worth labelling.")
        print("")
        return 1
    rows = sheet_rows(picked, records)
    write_labels(labels_path, rows)
    review_sheet.write_chunk_text(text_path, picked, records)
    summarise_labels(labels_path, text_path, picked, rows)
    return 0


def wilson(successes: int, total: int) -> Optional[Tuple[float, float]]:
    """The 95 percent interval for a ratio, from the Wilson score formula.

    Chosen over the textbook normal approximation because a labelled set is small and a
    ratio near 0 or 1 is common, where that approximation gives an interval that runs
    past zero or one and claims more precision than the sample holds.
    """
    if total <= 0:
        return None
    share = float(successes) / float(total)
    z_squared = Z_95 * Z_95
    denominator = 1.0 + z_squared / total
    centre = (share + z_squared / (2.0 * total)) / denominator
    variance = (share * (1.0 - share) / total) + (z_squared / (4.0 * total * total))
    spread = Z_95 * math.sqrt(variance) / denominator
    return (max(0.0, centre - spread), min(1.0, centre + spread))


def with_interval(value: Optional[float],
                  interval: Optional[Tuple[float, float]]) -> str:
    """A ratio with its 95 percent interval, or a word when there is nothing to compute."""
    if value is None:
        return "not measured"
    text = format(value, ".3f")
    if interval is None:
        return text
    return text + " [" + format(interval[0], ".3f") + ", " + format(interval[1], ".3f") + "]"


def type_counts(rows: List[Dict[str, str]], kind: str) -> Dict[str, int]:
    """How many type verdicts are yes, no, blank, or something the sheet cannot use."""
    counts = {"yes": 0, "no": 0, "blank": 0, "bad": 0}
    for row in rows:
        if row["kind"] != kind:
            continue
        answer = str(row.get(TYPE_COLUMN) or "").strip().lower()
        if answer == "yes":
            counts["yes"] = counts["yes"] + 1
        elif answer == "no":
            counts["no"] = counts["no"] + 1
        elif answer:
            counts["bad"] = counts["bad"] + 1
        else:
            counts["blank"] = counts["blank"] + 1
    return counts


def print_kind_block(label: str, counts: Dict[str, int], types: Dict[str, int]) -> None:
    """One kind of item: the counts that made each ratio, then the ratio with its interval."""
    produced = counts["correct"] + counts["wrong"]
    stated = counts["correct"] + counts["missing"]
    precision = score_review.share(counts["correct"], produced)
    recall = score_review.share(counts["correct"], stated)
    f1 = score_review.f1_of(precision, recall)
    print("  " + label + "   correct " + str(counts["correct"]) + ", wrong "
          + str(counts["wrong"]) + ", missing " + str(counts["missing"])
          + ", unreviewed " + str(counts["unreviewed"]))
    print("    " + "precision".ljust(BLOCK_WIDTH) + str(counts["correct"]) + "/" + str(produced)
          + " = " + with_interval(precision, wilson(counts["correct"], produced)))
    print("    " + "recall".ljust(BLOCK_WIDTH) + str(counts["correct"]) + "/" + str(stated)
          + " = " + with_interval(recall, wilson(counts["correct"], stated)))
    print("    " + "f1".ljust(BLOCK_WIDTH) + with_interval(
        f1, wilson(2 * counts["correct"],
                   2 * counts["correct"] + counts["wrong"] + counts["missing"])))
    judged = types["yes"] + types["no"]
    print("    " + "type accuracy".ljust(BLOCK_WIDTH) + str(types["yes"]) + "/" + str(judged)
          + " = " + with_interval(score_review.share(types["yes"], judged),
                                  wilson(types["yes"], judged)))
    if types["blank"]:
        print("    " + "rows with no type verdict".ljust(BLOCK_WIDTH) + str(types["blank"]))
    if types["bad"]:
        print("    " + "type verdicts not yes or no".ljust(BLOCK_WIDTH) + str(types["bad"])
              + "  (counted as blank)")


def quote_counts(rows: List[Dict[str, str]], texts: Dict[str, str]) -> Dict[str, int]:
    """The quotes on these rows that are in their chunk, for the same rows a person judged."""
    counts = {"checked": 0, "in_chunk": 0}
    for row in rows:
        if row["kind"] != "relationship":
            continue
        quote = str(row.get("evidence") or "")
        text = texts.get(str(row.get("chunk_id") or ""), "")
        if not quote.strip() or not text:
            continue
        counts["checked"] = counts["checked"] + 1
        if evidence_in_text(quote, text):
            counts["in_chunk"] = counts["in_chunk"] + 1
    return counts


def print_evidence_block(rows: List[Dict[str, str]], texts: Dict[str, str]) -> None:
    """Whether the quote supports the edge, and whether the quote is even in the chunk."""
    judged = score_review.evidence_tally(rows)
    supported = judged["supported"]
    unsupported = judged["unsupported"]
    decided = supported + unsupported
    quotes = quote_counts(rows, texts)
    print("  evidence   supported " + str(supported) + ", not supported " + str(unsupported)
          + ", unreviewed " + str(judged["unreviewed"]))
    print("    " + "pass rate, judged".ljust(BLOCK_WIDTH) + str(supported) + "/" + str(decided)
          + " = " + with_interval(score_review.share(supported, decided),
                                  wilson(supported, decided)))
    print("    " + "in the chunk, checked".ljust(BLOCK_WIDTH) + str(quotes["in_chunk"]) + "/"
          + str(quotes["checked"]) + " = "
          + score_review.shown(score_review.share(quotes["in_chunk"], quotes["checked"])))
    if judged["no_quote"]:
        print("    " + "relationships with no quote".ljust(BLOCK_WIDTH) + str(judged["no_quote"]))
    if judged["correct_but_unsupported"]:
        print("    " + "true, quote does not support it".ljust(BLOCK_WIDTH)
              + str(judged["correct_but_unsupported"]))
    if judged["wrong_but_supported"]:
        print("    " + "wrong, quote does support it".ljust(BLOCK_WIDTH)
              + str(judged["wrong_but_supported"]))


def judged_row(row: Dict[str, str]) -> bool:
    """Whether a person has actually decided something on this row.

    The add- rows leave the sheet with "missing" already in the verdict column, so a
    verdict alone does not mean a decision was made; the item has to be filled in.
    """
    if row["kind"] in score_review.ADD_KINDS:
        return bool(row["item"]) or str(row.get(TYPE_COLUMN) or "").strip() != ""
    if row["verdict"] in ("correct", "wrong"):
        return True
    if str(row.get("evidence_verdict") or "").strip():
        return True
    return str(row.get(TYPE_COLUMN) or "").strip() != ""


def judged_chunks(rows: List[Dict[str, str]]) -> Dict[str, bool]:
    """Which chunks carry at least one real decision, keyed the way the sheet keys them."""
    seen: Dict[str, bool] = {}
    for row in rows:
        key = str(row.get("case") or "") + "|" + str(row.get("chunk_id") or "")
        seen[key] = seen.get(key, False) or judged_row(row)
    return seen


def keep_this_run(rows: List[Dict[str, str]],
                  records: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, str]], int]:
    """The rows for chunks this run recorded, and how many belong to some other run.

    A labels file made from one run must never be scored against another run's records,
    so a row whose chunk id this run did not record is left out and counted.
    """
    kept: List[Dict[str, str]] = []
    foreign = 0
    for row in rows:
        if str(row.get("chunk_id") or "") in records:
            kept.append(row)
        else:
            foreign = foreign + 1
    return kept, foreign


def print_scored(labels_path: Path, rows: List[Dict[str, str]], foreign: int,
                 problems: List[str], texts: Dict[str, str], show: int) -> None:
    """The labelled block: each ratio with its interval, and what rests on how much."""
    reviewed = judged_chunks(rows)
    decided = len([key for key in reviewed if reviewed[key]])
    judged = len([row for row in rows if judged_row(row)])
    print("  " + "labels file".ljust(34) + shown(labels_path))
    print("  " + "chunks in the labels file".ljust(34) + str(len(reviewed)))
    print("  " + "chunks with at least one verdict".ljust(34) + str(decided))
    print("  " + "rows judged".ljust(34) + str(judged) + " of " + str(len(rows)))
    if foreign:
        print("  " + "rows for a chunk this run has no record for".ljust(34) + str(foreign)
              + "  (not scored)")
    if problems:
        print("")
        print("  the sheet has " + str(len(problems)) + " row(s) that cannot be scored:")
        for problem in problems[:10]:
            print("    " + problem)
    if decided == 0:
        print("")
        print("  Nothing has a verdict yet, so there is nothing to score. Fill in the")
        print("  verdict column of " + shown(labels_path) + " and run this again.")
        print("")
        return
    print("")
    print_kind_block("entities", score_review.tally(rows, "entity"),
                     type_counts(rows, "entity"))
    print("")
    print_kind_block("relationships", score_review.tally(rows, "relationship"),
                     type_counts(rows, "relationship"))
    print("")
    print_evidence_block(rows, texts)
    score_review.print_problems(rows, show)
    print("")
    print("  per chunk, worst first:")
    for entry in score_review.chunk_table(rows)[:15]:
        print("    " + str(entry["chunk_id"])[:38].ljust(40)
              + "correct " + str(entry["correct"]).rjust(3)
              + "  wrong " + str(entry["wrong"]).rjust(3)
              + "  missing " + str(entry["missing"]).rjust(3)
              + "  blank " + str(entry["blank"]).rjust(3))
    print("")
    print("  Intervals are 95 percent Wilson score intervals. F1's interval is taken on")
    print("  2*correct / (2*correct + wrong + missing), which is the same ratio.")
    print("  These rest on " + str(decided) + " chunk(s). A bigger sheet moves them more.")
    print("  Recall counts only what was labelled: a row left blank is not a miss.")
    print("")


def main(argv: List[str] = None) -> int:
    """Read one run, write its labels file or score the one it has."""
    args = parse_args(argv)
    run_dir = use_run(args.run)
    if not run_dir.is_dir():
        print("")
        print("  No run folder at " + shown(run_dir) + ".")
        print("  Pass the folder step 02 wrote, for example --run data/runs/2026-12-26-night.")
        print("")
        return 1
    records_path = run_dir / "records.jsonl"
    if not records_path.exists():
        print("")
        print("  No records at " + shown(records_path) + ".")
        print("  Run python app/extraction/02_extract.py first.")
        print("")
        return 1
    records, skipped = review_sheet.read_records(records_path)
    if not records:
        print("")
        print("  " + shown(records_path) + " holds no record.")
        print("")
        return 1
    chunks = run_chunks(run_dir, records)
    texts = texts_of(chunks)
    if args.make_labels:
        count = len(records) if args.all else max(1, args.count)
        return make_labels(run_dir, records, count, args.force)
    labels_path = Path(args.labels).expanduser() if args.labels else run_dir / LABELS_NAME
    if args.labels and not labels_path.is_absolute():
        labels_path = REPO_ROOT / labels_path
    print_coverage(run_dir, coverage(records, chunks, texts, skipped))
    if not labels_path.exists():
        print_unlabelled(labels_path)
        return 0
    rows, problems = score_review.read_sheet(labels_path)
    kept, foreign = keep_this_run(rows, records)
    print_scored(labels_path, kept, foreign, problems, texts, args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
