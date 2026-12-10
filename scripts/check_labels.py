"""Check a filled label file in plain words before a run scores it.

It reports what is wrong and where, in words, and never edits the file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.extraction_benchmark import identity
from app.graph.ontology import load_ontology


def load_chunks(path):
    texts = {}
    if not path:
        return texts
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            chunk = json.loads(line)
            texts[str(chunk["chunk_id"])] = chunk["text"]
    return texts


def check_entity(chunk_id, index, entity, types, problems):
    where = chunk_id + ", entity " + str(index + 1)
    if not isinstance(entity, dict):
        problems.append(where + ": should be { } with canonical_name and entity_type")
        return
    name = entity.get("canonical_name")
    if not isinstance(name, str) or not name.strip():
        problems.append(where + ": canonical_name is missing")
    kind = entity.get("entity_type")
    if kind not in types:
        problems.append(where + ": entity_type must be one of " + ", ".join(types))


def check_relationship(chunk_id, index, edge, relations, names, problems):
    where = chunk_id + ", relationship " + str(index + 1)
    if not isinstance(edge, dict):
        problems.append(where + ": should be { } with relationship_type, source_entity, target_entity")
        return
    kind = edge.get("relationship_type")
    if kind not in relations:
        problems.append(where + ": relationship_type must be one of "
                        + ", ".join(sorted(relations)))
    for field in ("source_entity", "target_entity"):
        value = edge.get(field)
        if not isinstance(value, str) or not value.strip():
            problems.append(where + ": " + field + " is missing")
        elif names and value.strip().casefold() not in names:
            problems.append(where + ": " + field + " " + repr(value)
                            + " is not one of this chunk's entities")


def check_labels(labels, texts, ontology, problems):
    types = list(ontology.entity_types)
    relations = ontology.relations
    reviewed = 0
    entities = 0
    edges = 0
    for chunk_id, label in sorted(labels.items()):
        if chunk_id not in texts and texts:
            problems.append(chunk_id + ": this chunk id is not in the chunk file")
            continue
        if not isinstance(label, dict):
            problems.append(chunk_id + ": should be { } with reviewed, entities, relationships")
            continue
        if not isinstance(label.get("reviewed"), bool):
            problems.append(chunk_id + ": reviewed must be true or false")
        if label.get("reviewed") is True:
            reviewed += 1
        if texts and chunk_id in texts and label.get("source_hash") != identity(texts[chunk_id]):
            problems.append(chunk_id + ": source_hash does not match the chunk text; "
                            "do not edit the text field")
        gold_entities = label.get("entities")
        if not isinstance(gold_entities, list):
            problems.append(chunk_id + ": entities must be a list, even an empty one")
            gold_entities = []
        for index, entity in enumerate(gold_entities):
            check_entity(chunk_id, index, entity, types, problems)
        names = {str(entity.get("canonical_name", "")).strip().casefold()
                 for entity in gold_entities if isinstance(entity, dict)}
        gold_edges = label.get("relationships")
        if not isinstance(gold_edges, list):
            problems.append(chunk_id + ": relationships must be a list, even an empty one")
            gold_edges = []
        for index, edge in enumerate(gold_edges):
            check_relationship(chunk_id, index, edge, relations, names, problems)
        groups = label.get("name_groups", [])
        if not isinstance(groups, list):
            problems.append(chunk_id + ": name_groups must be a list, even an empty one")
        entities += len(gold_entities)
        edges += len(gold_edges)
    return reviewed, entities, edges


def main():
    parser = argparse.ArgumentParser(description="Check a filled label file.")
    parser.add_argument("--labels", default="reports/labels-15.json")
    parser.add_argument("--chunks", default="data/chunks/chunks.jsonl")
    parser.add_argument("--ontology", default="configs/ontology.json")
    args = parser.parse_args()

    labels_path = Path(args.labels)
    if not labels_path.exists():
        raise SystemExit("no label file at " + str(labels_path)
                         + "; run scripts/make_labels.py first")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    texts = load_chunks(args.chunks if Path(args.chunks).exists() else None)
    ontology = load_ontology(Path(args.ontology))
    problems = []
    reviewed, entities, edges = check_labels(labels, texts, ontology, problems)

    print(str(reviewed) + " of " + str(len(labels)) + " chunks marked reviewed")
    print(str(entities) + " entities and " + str(edges) + " relationships written")
    if not problems:
        print("no problems found; this file is ready to score")
        return 0
    print(str(len(problems)) + " problems found:")
    for problem in problems:
        print("  " + problem)
    return 1


if __name__ == "__main__":
    sys.exit(main())
