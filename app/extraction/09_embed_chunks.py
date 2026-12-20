"""Step 09: one embedding per extracted chunk, saved to a local file.

Every chunk that has a record gets embedded once, through Gemini's embedding endpoint
with the free-tier key from .env. The vectors are saved keyed by a hash of the text and
the model, so running this again embeds only what is new: the same chunk text is never
paid for twice, and a chunk whose text changed gets a fresh vector.

The file is rewritten after every embedding, so an interrupted run keeps the work it has
already done. Nothing here touches the records, Neo4j or the extraction.

Run:  python app/extraction/09_embed_chunks.py
      python app/extraction/09_embed_chunks.py --limit 5
      python app/extraction/09_embed_chunks.py --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction import qa_support as qa


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Which files to read and write, how many to do, and whether to start over."""
    parser = argparse.ArgumentParser(description="Embed every extracted chunk once.")
    parser.add_argument("--records", default=str(qa.RECORDS_PATH), help="the records file")
    parser.add_argument("--chunks", default=str(qa.CHUNKS_PATH),
                        help="the chunks file, which holds the text")
    parser.add_argument("--vectors", default=str(qa.VECTORS_PATH), help="the vectors file")
    parser.add_argument("--settings", default=str(qa.QA_CONFIG_PATH),
                        help="the settings file")
    parser.add_argument("--limit", type=int, default=0,
                        help="embed at most this many chunks this run (0 means all)")
    parser.add_argument("--force", action="store_true",
                        help="embed again even when a vector is already saved")
    return parser.parse_args(argv)


def work_list(records: List[Dict[str, Any]], texts: Dict[str, str],
              store: Dict[str, Any], model: str, force: bool) -> Dict[str, List[str]]:
    """Which chunk ids need a call, which are already done, and which have no text."""
    todo: List[str] = []
    reused: List[str] = []
    missing: List[str] = []
    for chunk_id in qa.record_chunk_ids(records):
        text = texts.get(chunk_id, "")
        if not text.strip():
            missing.append(chunk_id)
            continue
        if not force and qa.stored_vector(store, chunk_id, text, model):
            reused.append(chunk_id)
            continue
        todo.append(chunk_id)
    return {"todo": todo, "reused": reused, "missing": missing}


def embed_chunks(todo: List[str], texts: Dict[str, str], store: Dict[str, Any],
                 settings: Dict[str, Any], key: str, vectors_path: Path) -> int:
    """Embed each chunk and save after every one, so an interruption keeps the work."""
    embedded = 0
    for position, chunk_id in enumerate(todo, start=1):
        text = texts[chunk_id]
        vector = qa.embed_text(text, str(settings["document_task"]), settings, key)
        qa.put_vector(store, chunk_id, text, str(settings["embedding_model"]), vector)
        qa.save_vectors(store, vectors_path)
        embedded = embedded + 1
        print("  " + str(position).rjust(3) + " of " + str(len(todo)) + "  " + chunk_id
              + "  " + str(len(vector)) + " numbers")
    return embedded


def print_summary(records: int, work: Dict[str, List[str]], embedded: int,
                  store: Dict[str, Any], settings: Dict[str, Any],
                  vectors_path: Path) -> None:
    """What was embedded, what was reused, and where the vectors went."""
    print("")
    print("Step 09: embed the chunks")
    print("  " + "model".ljust(34) + str(settings["embedding_model"]))
    print("  " + "records, newest per chunk".ljust(34) + str(records))
    print("  " + "chunks with text".ljust(34)
          + str(len(work["todo"]) + len(work["reused"])))
    print("  " + "embedded this run".ljust(34) + str(embedded))
    print("  " + "reused from the vectors file".ljust(34) + str(len(work["reused"])))
    if work["missing"]:
        print("  " + "chunks with no text found".ljust(34) + str(len(work["missing"]))
              + "   (the chunks file does not hold them)")
    print("  " + "vectors in the file".ljust(34) + str(len(store["vectors"])))
    print("  " + "vectors".ljust(34) + qa.shown_path(vectors_path))
    print("")


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    qa.load_env_file()
    settings = qa.load_settings(Path(args.settings))
    key = qa.gemini_key()
    if not key:
        print("GEMINI_API_KEY is not set in the environment or in .env.")
        print("The embedding call needs it; nothing was embedded.")
        return 1
    records, older = qa.newest_records(Path(args.records))
    if older:
        print("  " + str(older) + " older record(s) skipped: one record per chunk counts")
    if not records:
        print("No records at " + qa.shown_path(Path(args.records)) + ".")
        return 1
    texts = qa.chunk_texts(Path(args.chunks))
    store = qa.load_vectors(Path(args.vectors))
    model = str(settings["embedding_model"])
    if store["model"] and store["model"] != model:
        print("The vectors file was made with " + store["model"] + " and the settings now")
        print("name " + model + ". Those two cannot be compared, so the old vectors are")
        print("ignored and every chunk is embedded again.")
        store = {"model": model, "vectors": {}}
    store["model"] = model
    work = work_list(records, texts, store, model, args.force)
    todo = work["todo"]
    if args.limit > 0:
        todo = todo[:args.limit]
    if not todo and not work["missing"]:
        print_summary(len(records), work, 0, store, settings, Path(args.vectors))
        print("  Every chunk already has a vector; nothing was called.")
        return 0
    if not texts:
        print("No chunk text at " + qa.shown_path(Path(args.chunks)) + ".")
        print("Step 09 embeds the text, so the chunks file has to be the one step 01 wrote.")
        return 1
    embedded = embed_chunks(todo, texts, store, settings, key, Path(args.vectors))
    print_summary(len(records), work, embedded, store, settings, Path(args.vectors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
