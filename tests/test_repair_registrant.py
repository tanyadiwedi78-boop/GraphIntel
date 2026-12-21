"""Offline tests for the no-model repair pass over an existing records file."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTION_DIR = REPO_ROOT / "app" / "extraction"


def load_step(file_name: str):
    """Import app/extraction/<file_name> by path, once per session."""
    path = EXTRACTION_DIR / file_name
    module_name = "repair_step_" + path.stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


repair = load_step("repair_registrant.py")


def registrant(name: str = "Apple Inc.", id_: str = "apple_inc",
               aliases: list = None) -> dict:
    """The filing's own company, as the model usually wrote it."""
    return {"canonical_id": id_, "canonical_name": name,
            "aliases": list(aliases if aliases is not None else ["Apple"]),
            "type": "ORGANIZATION", "description": "The registrant of this filing."}


def supplier() -> dict:
    """Another company in the same record."""
    return {"canonical_id": "acme_corp", "canonical_name": "Acme Corp", "aliases": [],
            "type": "ORGANIZATION", "description": "A supplier."}


def edge(source: str = "apple_inc", target: str = "acme_corp") -> dict:
    """One relationship in her shape."""
    return {"source": source, "target": target, "type": "DEPENDS_ON",
            "evidence": "Acme Corp depends on Apple for supply.",
            "fiscal_year": 2022, "source_chunk_id": "chunk-1"}


def record(entities: list = None, relationships: list = None, ticker: str = "AAPL",
           chunk_id: str = "chunk-1") -> dict:
    """One record as it sits in records.jsonl."""
    return {"metadata": {"chunk_id": chunk_id, "doc_id": "0000320193-22-000006",
                         "company_ticker": ticker, "filing_type": "8-K",
                         "fiscal_year": 2022, "section": "DOCUMENT", "page_number": None},
            "entities": list(entities or []),
            "relationships": list(relationships or [])}


def test_the_registrant_takes_the_ticker_id_and_keeps_its_name():
    repaired, row = repair.repair_record(record([registrant(), supplier()]))
    assert row["state"] == "repaired"
    found = [entity for entity in repaired["entities"]
             if entity["canonical_id"] == "aapl"]
    assert len(found) == 1
    assert found[0]["canonical_name"] == "Apple Inc."
    assert found[0]["aliases"] == ["Apple"]
    assert found[0]["description"] == "The registrant of this filing."


def test_the_edges_on_the_old_id_follow_it():
    repaired, row = repair.repair_record(record([registrant(), supplier()], [edge()]))
    assert repaired["relationships"][0]["source"] == "aapl"
    assert repaired["relationships"][0]["target"] == "acme_corp"
    assert row["edges"] == 1


def test_an_edge_with_the_registrant_as_target_is_moved_too():
    repaired, row = repair.repair_record(record([registrant(), supplier()],
                                                [edge(source="acme_corp", target="apple_inc")]))
    assert repaired["relationships"][0]["target"] == "aapl"
    assert row["edges"] == 1


def test_no_entity_and_no_relationship_is_added_or_removed():
    before = record([registrant(), supplier()], [edge(), edge(source="acme_corp")])
    repaired, _ = repair.repair_record(before)
    assert len(repaired["entities"]) == 2
    assert len(repaired["relationships"]) == 2
    assert [entity["canonical_name"] for entity in repaired["entities"]] == \
        [entity["canonical_name"] for entity in before["entities"]]


def test_every_other_field_is_left_as_it_was():
    before = record([registrant(), supplier()], [edge()])
    repaired, _ = repair.repair_record(before)
    assert repaired["metadata"]["fiscal_year"] == 2022
    assert repaired["metadata"]["company_ticker"] == "AAPL"
    assert repaired["relationships"][0]["evidence"] == "Acme Corp depends on Apple for supply."
    assert repaired["relationships"][0]["fiscal_year"] == 2022
    assert repaired["relationships"][0]["source_chunk_id"] == "chunk-1"
    assert repaired["entities"][1] == before["entities"][1]


def test_a_record_already_on_the_ticker_id_is_untouched():
    before = record([registrant(id_="aapl"), supplier()])
    repaired, row = repair.repair_record(before)
    assert row["state"] == "untouched"
    assert repaired == before
    assert "prompt_version" not in repaired["metadata"]


def test_a_record_with_no_registrant_is_left_alone_rather_than_injected():
    before = record([supplier()], [])
    repaired, row = repair.repair_record(before)
    assert row["state"] == "untouched"
    assert row["note"] == "no registrant entity"
    assert repaired == before


def test_two_registrant_entities_are_left_for_a_person():
    before = record([registrant(), registrant(name="AAPL", id_="aapl", aliases=[]), supplier()])
    repaired, row = repair.repair_record(before)
    assert row["state"] == "untouched"
    assert "two registrant entities" in row["note"]
    assert repaired == before


def test_a_repaired_record_is_marked_with_its_own_version():
    repaired, _ = repair.repair_record(record([registrant(), supplier()]))
    assert repaired["metadata"]["prompt_version"] == repair.REPAIRED_VERSION
    assert repair.REPAIRED_VERSION != repair.PROMPT_VERSION


def test_the_input_file_is_never_written(tmp_path):
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(record([registrant(), supplier()], [edge()])) + "\n",
                      encoding="utf-8")
    before = source.read_bytes()
    out = tmp_path / "records_repaired.jsonl"
    result = repair.repair_file(source, out)
    assert source.read_bytes() == before
    assert result["counts"]["repaired"] == 1
    written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert written["entities"][0]["canonical_id"] == "aapl"


def test_it_refuses_to_write_over_the_records_file(tmp_path, capsys):
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(record([registrant(), supplier()])) + "\n", encoding="utf-8")
    before = source.read_bytes()
    assert repair.main(["--records", str(source), "--out", str(source)]) == 2
    assert source.read_bytes() == before
    assert "refusing" in capsys.readouterr().out


def test_a_dry_run_writes_nothing(tmp_path, capsys):
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(record([registrant(), supplier()])) + "\n", encoding="utf-8")
    assert repair.main(["--records", str(source), "--dry-run"]) == 0
    assert not (tmp_path / "records_repaired.jsonl").exists()
    assert "dry run: nothing written" in capsys.readouterr().out


def test_the_counts_say_what_happened(tmp_path):
    lines = [json.dumps(record([registrant(), supplier()], [edge()], chunk_id="one")),
             json.dumps(record([registrant(id_="aapl")], [], chunk_id="two")),
             json.dumps(record([supplier()], [], chunk_id="three"))]
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = repair.repair_file(source, tmp_path / "out.jsonl")
    assert result["counts"] == {"records": 3, "repaired": 1, "untouched": 2, "edges": 1}
    assert [row["state"] for row in result["rows"]] == ["repaired", "untouched", "untouched"]


def test_the_table_prints_one_line_per_record_with_its_version(tmp_path, capsys):
    lines = [json.dumps(record([registrant(), supplier()], [edge()], chunk_id="one")),
             json.dumps(record([supplier()], [], chunk_id="two"))]
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    repair.main(["--records", str(source)])
    printed = capsys.readouterr().out
    assert "chunk_id" in printed and "version" in printed
    assert "apple_inc" in printed and "aapl" in printed
    assert repair.REPAIRED_VERSION in printed
    assert "records: 2, repaired: 1, untouched: 1, edges moved: 1" in printed
