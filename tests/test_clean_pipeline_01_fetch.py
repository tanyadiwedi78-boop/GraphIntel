"""Offline tests for stage 01: the corpus selection rules, without a network call."""
from __future__ import annotations

import pytest

pytest.importorskip("pipeline", reason="the pipeline package is not on this checkout")

from tests.pipeline_stage_loader import load_stage

stage = load_stage("01_fetch_filings.py")

COMPANIES = [
    {"name": "Microsoft", "ticker": "MSFT", "cik": "0000789019",
     "aliases": ["Microsoft Corporation"]},
    {"name": "NVIDIA", "ticker": "NVDA", "cik": "0001045810", "aliases": ["NVIDIA Corporation"]},
    {"name": "Advanced Micro Devices", "ticker": "AMD", "cik": "0000002488", "aliases": ["AMD"]},
]


def recent_fixture() -> dict:
    return {"accessionNumber": ["a1", "a2", "a3", "a4"],
            "form": ["10-K", "10-K", "8-K", "8-K"],
            "filingDate": ["2026-02-01", "2026-07-29", "2026-11-05", "2026-08-17"],
            "reportDate": ["2025-12-31", "2026-06-30", "2026-11-01", "2026-08-15"],
            "primaryDocument": ["d1.htm", "d2.htm", "d3.htm", "d4.htm"],
            "items": ["", "", "5.02", "1.01,2.03"]}


def test_recent_rows_reads_items_and_defaults_a_missing_list():
    rows = stage.recent_rows(recent_fixture())
    assert len(rows) == 4
    assert rows[0]["items"] == ""
    assert rows[3]["items"] == "1.01,2.03"
    without_items = recent_fixture()
    del without_items["items"]
    assert stage.recent_rows(without_items)[3]["items"] == ""


def test_items_of_splits_the_reported_item_numbers():
    assert stage.items_of({"items": "1.01, 2.03,9.01"}) == ["1.01", "2.03", "9.01"]
    assert stage.items_of({"items": ""}) == []


def test_pick_latest_annual_returns_the_most_recently_filed():
    rows = stage.recent_rows(recent_fixture())
    assert stage.pick_latest_annual(rows, "10-K")["accession"] == "a2"


def test_pick_latest_annual_returns_none_when_the_form_is_absent():
    rows = stage.recent_rows(recent_fixture())
    assert stage.pick_latest_annual(rows, "20-F") is None


def test_pick_event_candidates_puts_the_material_agreement_first():
    rows = stage.recent_rows(recent_fixture())
    candidates = stage.pick_event_candidates(rows, "8-K", "1.01", 4, "2024-01-01")
    assert candidates[0]["accession"] == "a4"
    assert len(candidates) == 2


def test_pick_event_candidates_skips_a_filing_older_than_the_window():
    rows = stage.recent_rows(recent_fixture())
    candidates = stage.pick_event_candidates(rows, "8-K", "1.01", 4, "2026-09-01")
    assert [row["accession"] for row in candidates] == ["a3"]


def test_event_rank_orders_named_counterparty_then_agreement_then_other():
    named = {"names_other_companies": ["NVIDIA"], "items": ["5.02"]}
    agreement = {"names_other_companies": [], "items": ["1.01"]}
    other = {"names_other_companies": [], "items": ["5.02"]}
    assert stage.event_rank(named, "1.01") == 0
    assert stage.event_rank(agreement, "1.01") == 1
    assert stage.event_rank(other, "1.01") == 2


def test_names_other_company_finds_an_alias_and_ignores_the_filer():
    text = "ACME competes with Microsoft Corporation and NVIDIA."
    found = stage.names_other_company(text, COMPANIES, "AMD")
    assert found == ["Microsoft", "NVIDIA"]
    assert stage.names_other_company("NVIDIA leads.", COMPANIES, "NVDA") == []


def test_choose_event_filings_respects_both_caps_and_prefers_a_named_counterparty():
    candidates = [
        {"ticker": "MSFT", "filed": "2026-12-01", "names_other_companies": []},
        {"ticker": "MSFT", "filed": "2026-11-01", "names_other_companies": ["NVIDIA"]},
        {"ticker": "NVDA", "filed": "2026-10-01", "names_other_companies": []},
        {"ticker": "NVDA", "filed": "2026-09-01", "names_other_companies": []},
    ]
    chosen = stage.choose_event_filings(candidates, 1, 2, "1.01")
    assert [entry["ticker"] for entry in chosen] == ["MSFT", "NVDA"]
    assert chosen[0]["names_other_companies"] == ["NVIDIA"]


def test_read_user_agent_stops_with_a_clear_message_without_an_email(monkeypatch):
    monkeypatch.delenv("EDGAR_USER_AGENT", raising=False)
    with pytest.raises(SystemExit) as raised:
        stage.read_user_agent()
    assert "EDGAR_USER_AGENT" in str(raised.value)
    monkeypatch.setenv("EDGAR_USER_AGENT", "Tanya tanya@example.com")
    assert stage.read_user_agent() == "Tanya tanya@example.com"


def test_load_corpus_stops_on_a_company_without_a_cik(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text('{"companies": [{"name": "X", "ticker": "X"}]}', encoding="utf-8")
    with pytest.raises(SystemExit):
        stage.load_corpus(path)
