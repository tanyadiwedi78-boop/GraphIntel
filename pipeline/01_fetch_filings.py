"""Stage 01: select the corpus and download it from SEC EDGAR.

Three companies (Microsoft, NVIDIA, AMD): each company's latest 10-K, plus
8-Ks that report a material agreement (Item 1.01) where the recent window has
any, so the corpus carries both structure (10-K Item 1 Business) and named
counterparties. Every filing and the rule that chose it are written to a
manifest, so the corpus can be described instead of trusted.

Run:  python pipeline/01_fetch_filings.py
"""
from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.corpus.edgar import EdgarClient, EdgarError, FilingMeta, save_filing
from pipeline import support

FILINGS_DIR = support.DATA_DIR / "filings"
MANIFEST_PATH = support.DATA_DIR / "corpus_manifest.json"


def read_user_agent() -> str:
    """The SEC-required name and email, read from .env so no address is hardcoded."""
    user_agent = os.environ.get("EDGAR_USER_AGENT", "").strip()
    if "@" in user_agent:
        return user_agent
    raise SystemExit(
        "EDGAR_USER_AGENT is missing or carries no email address.\n"
        "SEC asks every client to identify itself. In your .env add:\n"
        "  EDGAR_USER_AGENT=Your Name your@email\n"
        "then run this stage again.")


def load_corpus(path: Path) -> Dict[str, Any]:
    """Read and check the corpus config before any network call is made."""
    config = support.read_json(path)
    companies = config.get("companies")
    if not isinstance(companies, list) or not companies:
        raise SystemExit(str(path) + " needs a nonempty 'companies' list.")
    for company in companies:
        for field in ("name", "ticker", "cik"):
            if not company.get(field):
                raise SystemExit(str(path) + " has a company without '" + field + "'.")
    return config


def recent_rows(recent: Dict[str, Any]) -> List[Dict[str, str]]:
    """The submissions 'recent' arrays as one row per filing.

    'items' is empty for every form except 8-K, so a row carries it as a string
    and the caller splits it.
    """
    try:
        accessions = recent["accessionNumber"]
        forms = recent["form"]
        filed_dates = recent["filingDate"]
        report_dates = recent["reportDate"]
        documents = recent["primaryDocument"]
    except KeyError as error:
        raise EdgarError("submissions file is missing the field " + str(error)) from None
    items = recent.get("items")
    if not isinstance(items, list) or len(items) != len(accessions):
        items = [""] * len(accessions)
    rows = []
    for accession, form, filed, period, document, item_list in zip(
            accessions, forms, filed_dates, report_dates, documents, items):
        rows.append({"accession": accession, "form": form, "filed": filed,
                     "period": period, "document": document,
                     "items": item_list or ""})
    return rows


def items_of(row: Dict[str, str]) -> List[str]:
    """The reported item numbers of one filing, as separate strings."""
    parts = str(row.get("items", "")).split(",")
    found = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            found.append(cleaned)
    return found


def filing_meta(row: Dict[str, str], company: Dict[str, Any]) -> FilingMeta:
    """One chosen row as the metadata the downloader and the chunker both need."""
    return FilingMeta(cik=company["cik"], ticker=company["ticker"], form=row["form"],
                      accession=row["accession"], filed=row["filed"],
                      period=row["period"], primary_document=row["document"])


def pick_latest_annual(rows: List[Dict[str, str]], form: str) -> Optional[dict]:
    """The most recently filed annual report, or None when the window holds none."""
    annual = []
    for row in rows:
        if row["form"] == form:
            annual.append(row)
    if not annual:
        return None
    newest = annual[0]
    for row in annual:
        if row["filed"] > newest["filed"]:
            newest = row
    return newest


def pick_event_candidates(rows: List[Dict[str, str]], form: str, item: str,
                          limit: int, earliest_date: str) -> List[dict]:
    """Material-agreement filings first, then the most recent others, up to the limit.

    The others are kept because a company may file no Item 1.01 in the recent
    window; the corpus then still holds its recent 8-Ks instead of losing the company.
    A filing older than earliest_date is skipped: an old material agreement would
    otherwise outrank this year's news just for having Item 1.01.
    """
    agreements = []
    others = []
    for row in rows:
        if row["form"] != form:
            continue
        if row["filed"] < earliest_date:
            continue
        if item in items_of(row):
            agreements.append(row)
        else:
            others.append(row)
    agreements.sort(key=filed_date, reverse=True)
    others.sort(key=filed_date, reverse=True)
    candidates = agreements + others
    return candidates[:limit]


def earliest_event_date(years: int) -> str:
    """The oldest 8-K filing date allowed, as an ISO date string for a text comparison."""
    today = datetime.now(timezone.utc)
    return str(today.year - years) + today.strftime("-%m-%d")


def filed_date(entry: Dict[str, Any]) -> str:
    """Sort key: an ISO date string sorts correctly as text."""
    return entry["filed"]


def event_rank(entry: Dict[str, Any], item: str) -> int:
    """Sort key: a named counterparty first, then a material agreement, then anything else."""
    if entry["names_other_companies"]:
        return 0
    if item in (entry.get("items") or []):
        return 1
    return 2


def names_other_company(text: str, companies: List[Dict[str, Any]], own_ticker: str) -> List[str]:
    """Names of the other corpus companies that appear in this filing's own text.

    A literal name match is evidence that the filing mentions the company, never
    proof of the relationship the filing describes.
    """
    lowered = text.casefold()
    found = []
    for company in companies:
        if company["ticker"] == own_ticker:
            continue
        names = [company["name"]] + list(company.get("aliases") or [])
        for name in names:
            if name.casefold() in lowered:
                if company["name"] not in found:
                    found.append(company["name"])
    return found


def choose_event_filings(candidates: List[Dict[str, Any]], per_company_limit: int,
                         total_limit: int, item: str) -> List[Dict[str, Any]]:
    """Pick the final 8-Ks by rank, newest first within a rank, within both caps."""
    newest_first = sorted(candidates, key=filed_date, reverse=True)
    ordered = sorted(newest_first, key=partial(event_rank, item=item))
    chosen = []
    per_company: Dict[str, int] = {}
    for entry in ordered:
        ticker = entry["ticker"]
        if per_company.get(ticker, 0) >= per_company_limit:
            continue
        if len(chosen) >= total_limit:
            break
        chosen.append(entry)
        per_company[ticker] = per_company.get(ticker, 0) + 1
    return chosen


def download_entry(client: EdgarClient, row: Dict[str, str], company: Dict[str, Any],
                   reason: str, companies: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One filing downloaded into memory, with why it was chosen and who it names."""
    meta = filing_meta(row, company)
    text = client.download(meta)
    return {"meta": meta, "text": text, "reason": reason, "items": items_of(row),
            "ticker": meta.ticker, "filed": meta.filed,
            "names_other_companies": names_other_company(text, companies, meta.ticker)}


def save_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Write one filing and its sidecar, and return the manifest record for it."""
    path = save_filing(FILINGS_DIR, entry["meta"], entry["text"])
    meta = entry["meta"]
    return {"ticker": meta.ticker, "cik": meta.cik, "form": meta.form,
            "accession": meta.accession, "filed": meta.filed, "period": meta.period,
            "url": meta.url, "path": support.repo_path(path),
            "bytes": len(entry["text"].encode("utf-8")),
            "sha256": hashlib.sha256(entry["text"].encode("utf-8")).hexdigest(),
            "reason": entry["reason"],
            "names_other_companies": entry["names_other_companies"]}


def annual_reason(company: Dict[str, Any], form: str) -> str:
    """Why a filing is in the corpus: it is that company's latest annual report."""
    return "latest " + form + " for " + company["name"]


def event_reason(entry: Dict[str, Any], item: str) -> str:
    """Why an 8-K is in the corpus, said in terms of the rule that picked it."""
    named = entry["names_other_companies"]
    if item in entry["items"]:
        reason = "8-K with Item " + item + " (material agreement)"
    else:
        reason = "8-K without Item " + item + " (no material agreement in the recent window)"
    if named:
        reason = reason + "; names " + ", ".join(named)
    return reason


def record_order(record: Dict[str, Any]) -> tuple:
    """10-Ks first, then each company's 8-Ks newest first, so the manifest reads like the corpus."""
    form_rank = 0
    if record["form"] != "10-K":
        form_rank = 1
    return (form_rank, record["ticker"], record["filed"])


def print_manifest(manifest: Dict[str, Any]) -> None:
    """One line per filing, then the counts a reader needs to judge the corpus."""
    support.show_step("01", "corpus manifest")
    for record in manifest["filings"]:
        print("  " + record["ticker"].ljust(5) + record["form"].ljust(5)
              + record["filed"].ljust(12) + record["accession"].ljust(24)
              + record["reason"])
    support.show_row("filings in the corpus", len(manifest["filings"]))
    support.show_row("counts by form", manifest["counts"])
    support.show_row("manifest", support.repo_path(MANIFEST_PATH))


def main() -> int:
    config = load_corpus(support.CORPUS_CONFIG)
    user_agent = read_user_agent()
    companies = config["companies"]
    annual_form = config["annual_form"]
    event_form = config["event_form"]
    item = config["material_agreement_item"]

    annual_entries = []
    event_candidates = []
    client = EdgarClient(user_agent)
    try:
        for company in companies:
            recent = client.recent_submissions(company["cik"])
            rows = recent_rows(recent)
            annual_row = pick_latest_annual(rows, annual_form)
            if annual_row is None:
                raise SystemExit("No " + annual_form + " for " + company["name"]
                                 + " in the recent submissions window.")
            annual_entries.append(download_entry(client, annual_row, company,
                                                 annual_reason(company, annual_form), companies))
            candidates = pick_event_candidates(rows, event_form, item,
                                               config["event_candidates_per_company"],
                                               earliest_event_date(config["event_max_age_years"]))
            print("  " + company["ticker"] + ": " + str(len(candidates)) + " " + event_form
                  + " candidates downloaded for selection")
            for row in candidates:
                entry = download_entry(client, row, company, "8-K candidate", companies)
                event_candidates.append(entry)
    except EdgarError as error:
        print("EDGAR problem: " + str(error))
        return 1
    finally:
        client.close()

    chosen_events = choose_event_filings(event_candidates, config["event_limit_per_company"],
                                         config["event_limit_total"], item)
    minimum = config["event_minimum_total"]
    if len(chosen_events) < minimum:
        print("Only " + str(len(chosen_events)) + " " + event_form + " filings were found; the "
              "corpus needs at least " + str(minimum) + ".")
        print("Nothing was written. Widen the submissions window or lower event_minimum_total.")
        return 1

    records = []
    for entry in annual_entries:
        records.append(save_entry(entry))
    for entry in chosen_events:
        entry["reason"] = event_reason(entry, item)
        records.append(save_entry(entry))
    records.sort(key=record_order)

    counts: Dict[str, Any] = {annual_form: 0, event_form: 0, "naming_another_company": 0}
    for record in records:
        counts[record["form"]] = counts.get(record["form"], 0) + 1
        if record["names_other_companies"]:
            counts["naming_another_company"] = counts["naming_another_company"] + 1
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "user_agent_source": "EDGAR_USER_AGENT from your .env; the value itself is not recorded",
        "rules": {"annual_form": annual_form, "event_form": event_form,
                  "material_agreement_item": item,
                  "event_max_age_years": config["event_max_age_years"],
                  "event_limit_per_company": config["event_limit_per_company"],
                  "event_limit_total": config["event_limit_total"],
                  "event_minimum_total": minimum},
        "companies": companies,
        "filings": records,
        "counts": counts,
        "notes": config.get("notes", []),
    }
    support.write_json(MANIFEST_PATH, manifest)
    print_manifest(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
