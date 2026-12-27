"""Pure functions for the extraction phase: the chunk before the call, the answer after it.

Before a call: sanitise the text, hard-slice it, drop the chunks that cannot hold a
relationship, and recognise boilerplate so it never costs a request. After a call:
strip fences, parse, and validate her exact shape, including the rule that every
evidence string must appear in the chunk character for character.

Nothing here does I/O, retries or concurrency; 02_extract.py owns those.

Run:  nothing calls this file directly; 02_extract.py imports it.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from app.extraction.company_names import name_key
from app.extraction.contracts import squash_spaces
from app.extraction.extract_prompts import (MAX_ENTITIES, MAX_RELATIONSHIPS, MAX_CHUNK_CHARS,
                                            MIN_WORDS, entity_types, relationship_types)

# Where a sliced chunk may be cut: the ends of sentences first, spaces second, and only
# if the cut keeps this much of the window, so a slice never throws away more than a fifth.
SENTENCE_END_MARKERS = (". ", ".\n", "? ", "! ", "; ")
MIN_KEPT_SHARE = 0.8
from app.extraction.providers import CallFailure

EDGE_CASES = ("preflight_short", "boilerplate_empty", "boilerplate_cover_page",
              "boilerplate_furniture",
              "checkpoint_skipped", "cache_hit", "sliced_text", "sanitised_text",
              "schema_failure", "malformed_json", "empty_but_valid", "evidence_not_verbatim",
              "chunk_id_fixed", "fiscal_year_fixed", "extra_field_stripped",
              "json_object_switch", "duplicate_record_skipped", "self_reference_resolved",
              "self_reference_dropped", "rate_limit_failed",
              "model_rejected", "breaker_trip",
              "daily_cap", "provider_down", "resumed_run")

# Names a filing uses for the registrant itself. Whole-name matches only: a legal
# name that merely contains "Company", such as Ford Motor Company, is a real
# entity and must never be collapsed into the issuer. Extend this list, nothing else.
SELF_REFERENCE_FORMS = ("the company", "the registrant", "the issuer", "we", "our", "us")

BOILERPLATE_MARKERS = ("table of contents", "exhibit index", "power of attorney",
                       "signature page", "this page intentionally left blank")
BOILERPLATE_MAX_WORDS = 25
BOILERPLATE_MIN_DISTINCT = 8
# An 8-K cover page: the registrant, the Commission, the form and the check boxes.
# Gated on length and on several markers together, so Item text that merely names
# the registrant is never caught.
COVER_MARKERS = ("commission file number", "securities and exchange commission",
                 "registrant", "form 8-k", "date of report", "title of each class",
                 "trading symbol", "state or other jurisdiction of incorporation",
                 "irs employer identification", "written communications pursuant",
                 "pre-commencement communications", "soliciting material")
COVER_MIN_MARKERS = 3
COVER_MAX_WORDS = 200
SLUG_STRIP = re.compile(r"[^a-z0-9]+")
MAX_REASON_CHARS = 90
# A 429 names which of the provider's limits was hit. The per-minute ones clear in
# seconds, the per-day ones wait for UTC midnight, so they cannot be handled the same way.
LIMIT_PER_DAY_MARKERS = ("requests per day", "tokens per day", "(rpd)", "(tpd)",
                         "per day", "daily limit", "daily quota", "per-day")
LIMIT_PER_MINUTE_MARKERS = ("requests per minute", "tokens per minute", "(rpm)", "(tpm)",
                            "per minute", "per-minute", "too many requests", "rate limit")
# A retry-after this long is a day-scale wait even when the body says nothing.
RETRY_AFTER_DAILY_SECONDS = 300.0
# How many minute-limits in a row before this provider is set aside for the rest of the run.
MAX_MINUTE_LIMITS = 5
# How many times a 5xx is retried before the chunk moves to the next provider. A 503 is a
# provider under load, not a broken request, so it deserves the same backoff as a throttle.
MAX_SERVER_ATTEMPTS = 3
# How many 5xx answers in a row, across chunks, before the provider is treated as refusing
# every call and the run stops. Nine rather than five because one bad chunk can legitimately
# answer 5xx four times on its own (one attempt and three retries) before it is given up.
MAX_SERVER_STREAK = 9
MAX_SLOWDOWN = 8.0
CHARS_PER_TOKEN = 4


def shown_path_text(path: str) -> str:
    """A path as text, so a report never fails on a missing attribute."""
    return str(path)


def sanitise(text: Any) -> Tuple[str, bool]:
    """Text as UTF-8 with unreadable bytes and null bytes removed, and whether it changed."""
    original = "" if text is None else str(text)
    cleaned = original.encode("utf-8", "ignore").decode("utf-8")
    cleaned = cleaned.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    return cleaned, cleaned != original


def slice_text(text: str, limit: int = MAX_CHUNK_CHARS) -> Tuple[str, bool]:
    """The first limit characters, cut back to a sentence end when one is close by.

    Only an oversized chunk is ever sliced, and a cut mid-word leaves the model a tail
    that no verbatim evidence quote can match, so the cut lands on the last sentence end
    inside the window, or the last space, and only if that keeps most of the window.
    """
    if len(text) <= limit:
        return text, False
    window = text[:limit]
    floor = int(limit * MIN_KEPT_SHARE)
    sentence_end = -1
    for marker in SENTENCE_END_MARKERS:
        found = window.rfind(marker)
        if found > sentence_end:
            sentence_end = found
    if sentence_end >= floor:
        return window[:sentence_end + 1].rstrip(), True
    space = window.rfind(" ")
    if space >= floor:
        return window[:space].rstrip(), True
    return window, True


def word_count(text: str) -> int:
    """Whitespace-separated words, which is the count the pre-flight rule uses."""
    return len(text.split())


def preflight(text: str) -> Dict[str, Any]:
    """Whether a chunk can hold a relationship at all, and why not when it cannot.

    One rule only, and it counts words rather than letters: a financial table is
    mostly digits and used to be thrown away by a letter-ratio test.
    """
    if word_count(text) < MIN_WORDS:
        return {"ok": False, "reason": "preflight_short"}
    return {"ok": True, "reason": ""}


def is_cover_page(text: str) -> bool:
    """True for a filing cover page: short, and carrying several cover markers at once."""
    if word_count(text) > COVER_MAX_WORDS:
        return False
    lowered = text.lower()
    found = 0
    for marker in COVER_MARKERS:
        if marker in lowered:
            found = found + 1
    return found >= COVER_MIN_MARKERS


def is_furniture(text: str) -> bool:
    """True for page furniture: a marker with little else, or almost no vocabulary at all.

    The vocabulary floor is deliberately low. A real 35-word chunk can hold only
    about twenty distinct long words, so a higher floor would skip genuine text.
    """
    lowered = text.lower()
    if word_count(text) < BOILERPLATE_MAX_WORDS:
        for marker in BOILERPLATE_MARKERS:
            if marker in lowered:
                return True
    distinct = set()
    for token in re.findall(r"[a-z]{4,}", lowered):
        if token not in BOILERPLATE_MARKERS:
            distinct.add(token)
    return len(distinct) < BOILERPLATE_MIN_DISTINCT


def boilerplate_rule(text: str) -> str:
    """Which boilerplate rule this chunk falls under, or an empty string when it is real text.

    A cover page names the registrant and the Commission and nothing else, so it can
    never produce a relationship; it is caught by its own markers and its length.
    """
    if is_cover_page(text):
        return "cover_page"
    if is_furniture(text):
        return "furniture"
    return ""


def is_boilerplate(text: str) -> bool:
    """True when either boilerplate rule claims the chunk."""
    return boilerplate_rule(text) != ""


def fiscal_year_of(chunk: Dict[str, Any]) -> Optional[int]:
    """The fiscal year from the period, else from the filing date, else None."""
    for field in ("period", "filed"):
        value = str(chunk.get(field) or "").strip()
        if len(value) >= 4 and value[:4].isdigit():
            return int(value[:4])
    return None


def doc_id_of(chunk: Dict[str, Any]) -> str:
    """The document id: the accession when the chunk carries one, else ticker-form-period."""
    accession = str(chunk.get("accession") or "").strip()
    if accession:
        return accession
    parts = [str(chunk.get("ticker") or ""), str(chunk.get("form") or ""),
             str(chunk.get("period") or "")]
    return "-".join(parts)


def page_number_of(chunk: Dict[str, Any]) -> Optional[int]:
    """The page the chunker recorded, or None when the chunker did not record one."""
    for field in ("page_number", "page"):
        value = chunk.get(field)
        if isinstance(value, int):
            return value
    return None


def metadata_block(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Her metadata block, filled from the chunk record because every field is known."""
    return {"chunk_id": str(chunk.get("chunk_id") or ""),
            "doc_id": doc_id_of(chunk),
            "company_ticker": str(chunk.get("ticker") or ""),
            "filing_type": str(chunk.get("form") or ""),
            "fiscal_year": fiscal_year_of(chunk),
            "section": str(chunk.get("item_id") or ""),
            "page_number": page_number_of(chunk)}


def strip_fences(raw_text: Any) -> Optional[str]:
    """The JSON inside a ```json fence, or the text as it came when there is no fence."""
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    if text.startswith("```"):
        text = text[3:]
        if text[:4].lower() == "json":
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def parse_payload(raw_text: Any) -> Optional[dict]:
    """A model answer as a dictionary, or None when it is not a JSON object."""
    text = strip_fences(raw_text)
    if text is None:
        return None
    try:
        payload = json.loads(text)
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def slugify(name: str) -> str:
    """The canonical_id form of a name: lower case, words joined by single underscores."""
    return SLUG_STRIP.sub("_", str(name).strip().lower()).strip("_")


# Typography a model tidies without changing a word: the chunker leaves "April 2 8 , 2022"
# and a curly quote where the filing had a straight one, and a quote that tidies either
# is still the same sentence. Nothing else is normalised: this stays a substring test.
EVIDENCE_REPLACEMENTS = (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                         ("\u2013", "-"), ("\u2014", "-"), ("\u2026", "..."), ("\u00a0", " "))


SPACE_BEFORE_PUNCTUATION = re.compile(r" (?=[,.;:)%])")
SPACE_BETWEEN_DIGITS = re.compile(r"(?<=\d) (?=\d)")


def evidence_form(text: Any) -> str:
    """Text as the evidence check compares it: one space between words, ASCII quotes.

    The two spacing rules are what a PDF-extracted chunk does to numbers and punctuation
    - "April 2 8 , 2022" - and a model tidies that when it quotes, so both sides are put
    in the same form before the substring test. The words themselves are untouched.
    """
    cleaned = str(text or "")
    for source, target in EVIDENCE_REPLACEMENTS:
        cleaned = cleaned.replace(source, target)
    cleaned = squash_spaces(cleaned)
    cleaned = SPACE_BEFORE_PUNCTUATION.sub("", cleaned)
    cleaned = SPACE_BETWEEN_DIGITS.sub("", cleaned)
    return cleaned


def evidence_in_text(quote: str, text: str) -> bool:
    """True when the quote appears in the chunk, after both sides are normalised.

    The comparison is still verbatim: the words, their order and their case must match.
    What it no longer punishes is spacing and typography that the chunker or the model
    changed, which is what a PDF-extracted "April 2 8 , 2022" produces on both sides.
    """
    if not quote.strip():
        return False
    return evidence_form(quote) in evidence_form(text)


def is_self_reference(name: str) -> bool:
    """True when the whole canonical name is a form a filing uses for itself."""
    text = " ".join(str(name).lower().split())
    text = text.strip(" .,'\"")
    return text in SELF_REFERENCE_FORMS


def resolve_self_references(entities: List[Dict[str, Any]],
                            relationships: List[Dict[str, Any]],
                            ticker: str) -> Dict[str, Any]:
    """Point the registrant's own names at the company, so it never becomes its own node.

    "The Company" in an Apple filing is Apple. The entity is renamed to the ticker's
    canonical id and the old name is kept as an alias, every relationship that pointed
    at it is repointed, and a relationship that ends up pointing at itself is dropped.
    With no ticker there is nothing to resolve to, so the entity is dropped instead.
    """
    ticker_text = str(ticker or "").strip()
    target_id = slugify(ticker_text)
    id_map: Dict[str, str] = {}
    kept: List[Dict[str, Any]] = []
    resolved = 0
    dropped = 0
    known = set()
    for entity in entities:
        known.add(entity["canonical_id"])
    for entity in entities:
        if target_id and entity["canonical_id"] == target_id:
            # The registrant already carries the ticker's id, and its own name is kept.
            kept.append(entity)
            continue
        if not is_self_reference(entity["canonical_name"]) or entity["type"] != "ORGANIZATION":
            kept.append(entity)
            continue
        if not target_id:
            id_map[entity["canonical_id"]] = ""
            dropped = dropped + 1
            continue
        id_map[entity["canonical_id"]] = target_id
        resolved = resolved + 1
        existing = None
        for other in kept:
            if other["canonical_id"] == target_id:
                existing = other
        if existing is not None:
            if entity["canonical_name"] not in existing["aliases"]:
                existing["aliases"].append(entity["canonical_name"])
            continue
        renamed = dict(entity)
        renamed["canonical_id"] = target_id
        renamed["canonical_name"] = ticker_text
        aliases = list(entity["aliases"])
        if entity["canonical_name"] not in aliases:
            aliases.append(entity["canonical_name"])
        renamed["aliases"] = aliases
        kept.append(renamed)
    kept_ids = set()
    for entity in kept:
        kept_ids.add(entity["canonical_id"])
    final = []
    loops = 0
    for row in relationships:
        source = id_map.get(row["source"], row["source"])
        target = id_map.get(row["target"], row["target"])
        if not source or not target:
            continue
        if source not in kept_ids or target not in kept_ids:
            continue
        if source == target:
            loops = loops + 1
            continue
        fixed = dict(row)
        fixed["source"] = source
        fixed["target"] = target
        final.append(fixed)
    return {"entities": kept, "relationships": final, "resolved": resolved,
            "dropped": dropped, "loops": loops, "target": target_id}


# A type that only says "this sentence named two things". The prompt no longer offers it
# (see PROMPT_HIDDEN_RELATIONSHIPS in extract_prompts.py), and an answer that carries one
# anyway loses that edge and keeps everything else, counted so the loss is visible.
CATCH_ALL_RELATIONSHIPS = ("MENTIONS",)

REGISTRANT_ALIASES = ("The Company", "the Company", "we", "our", "us", "the Registrant",
                      "the issuer")


def flat_line(text: str) -> str:
    """One line as it is compared: lower case, single spaces, no punctuation at the edges."""
    return " ".join(str(text).lower().split()).strip(" .,:;\"'()[]-")


def heading_only(name: str, text: str) -> bool:
    """True when the name is written only as a line of its own, never inside a sentence."""
    target = flat_line(name)
    if not target:
        return False
    seen = False
    for line in str(text).splitlines():
        line_text = flat_line(line)
        if target not in line_text:
            continue
        seen = True
        rest = line_text.replace(target, "")
        if any(char.isalnum() for char in rest):
            return False
    return seen


def drop_heading_only_entities(entities: List[Dict[str, Any]],
                               chunk: dict) -> Dict[str, Any]:
    """The entities kept, and the ones dropped because the name is only a heading."""
    text = str(chunk.get("text") or "")
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for entity in entities:
        if heading_only(str(entity.get("canonical_name") or ""), text):
            dropped.append(entity)
            continue
        kept.append(entity)
    return {"entities": kept, "dropped": dropped}


def drop_relationships_to(relationships: Any, dropped_ids: List[str]) -> Tuple[Any, int]:
    """Relationships with an end on a dropped entity, and how many were dropped."""
    if not isinstance(relationships, list) or not dropped_ids:
        return relationships, 0
    kept = []
    dropped = 0
    for row in relationships:
        if not isinstance(row, dict):
            kept.append(row)
            continue
        source = str(row.get("source") or "")
        target = str(row.get("target") or "")
        if source in dropped_ids or target in dropped_ids:
            dropped = dropped + 1
            continue
        kept.append(row)
    return kept, dropped


def registrant_aliases(text: str) -> List[str]:
    """The self-reference phrases the chunk uses, once each, in a fixed order."""
    lowered = " " + " ".join(str(text).lower().split()) + " "
    found: List[str] = []
    seen: List[str] = []
    for phrase in REGISTRANT_ALIASES:
        key = phrase.lower()
        if key in seen:
            continue
        if " " + key + " " in lowered:
            found.append(phrase)
            seen.append(key)
    return found


def assign_canonical_ids(entities: Any) -> Any:
    """Give every entity the slug of its own name, whatever id came with it."""
    if not isinstance(entities, list):
        return entities
    filled = []
    for entity in entities:
        if not isinstance(entity, dict):
            filled.append(entity)
            continue
        copy = dict(entity)
        copy["canonical_id"] = slugify(str(copy.get("canonical_name") or ""))
        filled.append(copy)
    return filled


def add_alias(aliases: List[str], value: str) -> None:
    """Add one alias unless it is already there, ignoring case."""
    wanted = str(value or "").strip()
    if not wanted:
        return
    for alias in aliases:
        if str(alias).strip().lower() == wanted.lower():
            return
    aliases.append(wanted)


def matches_company_name(entity: Dict[str, Any], company: str) -> bool:
    """True when the entity carries the filing company's name, whatever suffix it adds."""
    wanted = name_key(company)
    if not wanted:
        return False
    names = [str(entity.get("canonical_name") or "")]
    for alias in entity.get("aliases") or []:
        names.append(str(alias))
    for name in names:
        if name_key(name) == wanted:
            return True
    return False


def is_the_registrant(entity: Dict[str, Any], ticker: str, ticker_id: str,
                      company: str = "") -> bool:
    """True when this entity is the filing's own company, however the model named it."""
    canonical_id = str(entity.get("canonical_id") or "").strip()
    canonical_name = str(entity.get("canonical_name") or "").strip()
    lowered_ticker = ticker.strip().lower()
    if ticker_id and canonical_id == ticker_id:
        return True
    if lowered_ticker and canonical_id.lower() == lowered_ticker:
        return True
    if lowered_ticker and canonical_name.lower() == lowered_ticker:
        return True
    if company and str(entity.get("type") or "") == "ORGANIZATION":
        if matches_company_name(entity, company):
            return True
    for alias in entity.get("aliases") or []:
        text = str(alias).strip().lower()
        if lowered_ticker and text == lowered_ticker:
            return True
        if is_self_reference(text) and str(entity.get("type") or "") == "ORGANIZATION":
            return True
    if str(entity.get("type") or "") != "ORGANIZATION":
        return False
    return is_self_reference(canonical_name)


def normalise_registrant(entity: Dict[str, Any], ticker: str,
                         ticker_id: str, company: str = "") -> Dict[str, Any]:
    """The registrant under the ticker's id, with its name kept as the display name."""
    normalised = dict(entity)
    normalised["canonical_id"] = ticker_id
    name = str(entity.get("canonical_name") or "").strip()
    if not name or name_key(name) == name_key(ticker):
        name = company or name or ticker
    normalised["canonical_name"] = name
    aliases = []
    for alias in entity.get("aliases") or []:
        text = str(alias)
        if is_self_reference(text):
            # "The Company", "we", "our": true of every filing, so they identify nothing.
            # They are not carried into the record, whatever the model wrote.
            continue
        add_alias(aliases, text)
    add_alias(aliases, name)
    add_alias(aliases, ticker)
    normalised["aliases"] = aliases
    return normalised


def drop_self_loops(relationships: Any) -> Tuple[Any, int]:
    """Relationships whose two ends are the same entity, and how many were dropped."""
    if not isinstance(relationships, list):
        return relationships, 0
    kept = []
    loops = 0
    for row in relationships:
        if isinstance(row, dict) and str(row.get("source") or "") == str(row.get("target") or ""):
            loops = loops + 1
            continue
        kept.append(row)
    return kept, loops


def settle_registrant(entities: List[Dict[str, Any]], chunk: dict,
                      company: str = "") -> List[Dict[str, Any]]:
    """Leave the record with one registrant, and give it the ticker's id whatever it was called."""
    ticker = str(chunk.get("ticker") or "").strip()
    ticker_id = slugify(ticker)
    if not ticker_id:
        return entities
    settled: List[Dict[str, Any]] = []
    registrant = None
    for entity in entities:
        if not is_the_registrant(entity, ticker, ticker_id, company):
            settled.append(entity)
            continue
        if registrant is None:
            registrant = normalise_registrant(entity, ticker, ticker_id, company)
            settled.append(registrant)
            continue
        for alias in entity.get("aliases") or []:
            if is_self_reference(str(alias)):
                continue
            add_alias(registrant["aliases"], str(alias))
        if not is_self_reference(str(entity.get("canonical_name") or "")):
            add_alias(registrant["aliases"], str(entity.get("canonical_name") or ""))
    if registrant is None:
        settled.append({"canonical_id": ticker_id, "canonical_name": company or ticker,
                        "aliases": [],
                        "type": "ORGANIZATION",
                        "description": "The registrant of this filing."})
    return settled


def name_relationships_to_ids(relationships: Any, entities: List[Dict[str, Any]]) -> Any:
    """Point each relationship at the id of the entity whose name it writes."""
    if not isinstance(relationships, list):
        return relationships
    by_name: Dict[str, str] = {}
    for entity in entities:
        canonical_id = str(entity.get("canonical_id") or "")
        if not canonical_id:
            continue
        names = [str(entity.get("canonical_name") or "")]
        for alias in entity.get("aliases") or []:
            names.append(str(alias))
        for name in names:
            if name:
                by_name[slugify(name)] = canonical_id
    mapped = []
    for row in relationships:
        if not isinstance(row, dict):
            mapped.append(row)
            continue
        copy = dict(row)
        for side in ("source", "target"):
            value = str(copy.get(side) or "")
            copy[side] = by_name.get(slugify(value), value)
        mapped.append(copy)
    return mapped


def check_registrant(entities: List[Dict[str, Any]], chunk: dict,
                     company: str = "") -> List[str]:
    """Problems with the registrant entity, which every record must carry."""
    ticker = str(chunk.get("ticker") or "").strip()
    ticker_id = slugify(ticker)
    if not ticker_id:
        return []
    for entity in entities:
        if is_the_registrant(entity, ticker, ticker_id, company):
            return []
    return ["no registrant entity for the ticker " + ticker]


def check_entities(entities: Any, vocabulary: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the entity list, returning the cleaned list and every problem found."""
    problems: List[str] = []
    cleaned: List[Dict[str, Any]] = []
    if not isinstance(entities, list):
        return {"entities": [], "problems": ["entities is not a list"], "stripped": 0}
    if len(entities) > MAX_ENTITIES:
        problems.append("more than " + str(MAX_ENTITIES) + " entities")
    allowed = entity_types(vocabulary)
    seen: List[str] = []
    stripped = 0
    for position, entity in enumerate(entities, start=1):
        if not isinstance(entity, dict):
            problems.append("entity " + str(position) + " is not an object")
            continue
        name = str(entity.get("canonical_name") or "").strip()
        canonical_id = str(entity.get("canonical_id") or "").strip()
        if not name:
            problems.append("entity " + str(position) + " has no canonical_name")
            continue
        if canonical_id != slugify(name):
            problems.append("entity " + str(position) + " canonical_id is not the slug of its name")
            continue
        if canonical_id in seen:
            problems.append("entity " + str(position) + " repeats canonical_id " + canonical_id)
            continue
        kind = str(entity.get("type") or "").strip()
        if kind not in allowed:
            problems.append("entity " + str(position) + " type " + kind + " is not in the vocabulary")
            continue
        aliases = entity.get("aliases")
        if aliases is None:
            aliases = []
        if not isinstance(aliases, list):
            problems.append("entity " + str(position) + " aliases is not a list")
            continue
        clean_aliases = []
        for alias in aliases:
            clean_aliases.append(str(alias))
        for field in entity:
            if field not in ("canonical_id", "canonical_name", "aliases", "type", "description"):
                stripped = stripped + 1
        seen.append(canonical_id)
        cleaned.append({"canonical_id": canonical_id, "canonical_name": name,
                        "aliases": clean_aliases, "type": kind,
                        "description": str(entity.get("description") or "").strip()})
    return {"entities": cleaned, "problems": problems, "stripped": stripped}


def check_relationships(relationships: Any, entities: List[Dict[str, Any]], chunk: dict,
                        vocabulary: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the relationship list, fixing the two fields the chunk already knows."""
    problems: List[str] = []
    cleaned: List[Dict[str, Any]] = []
    fixes: List[str] = []
    stripped = 0
    evidence_rejected = 0
    catch_all_dropped = 0
    if not isinstance(relationships, list):
        return {"relationships": [], "problems": ["relationships is not a list"],
                "fixes": [], "stripped": 0, "evidence_rejected": 0, "proposed": 0,
                "catch_all_dropped": 0}
    if len(relationships) > MAX_RELATIONSHIPS:
        problems.append("more than " + str(MAX_RELATIONSHIPS) + " relationships")
    allowed = relationship_types(vocabulary)
    known = []
    for entity in entities:
        known.append(entity["canonical_id"])
    chunk_id = str(chunk.get("chunk_id") or "")
    fiscal_year = fiscal_year_of(chunk)
    text = str(chunk.get("text") or "")
    for position, row in enumerate(relationships, start=1):
        if not isinstance(row, dict):
            problems.append("relationship " + str(position) + " is not an object")
            continue
        source = str(row.get("source") or "").strip()
        target = str(row.get("target") or "").strip()
        if source not in known:
            problems.append("relationship " + str(position) + " source is not an entity in this record")
            continue
        if target not in known:
            problems.append("relationship " + str(position) + " target is not an entity in this record")
            continue
        if source == target:
            problems.append("relationship " + str(position) + " points at itself")
            continue
        kind = str(row.get("type") or "").strip()
        if kind in CATCH_ALL_RELATIONSHIPS:
            # Dropped, not rejected: the edge carries no query value, and failing the whole
            # record over it would throw away the entities and the real edges beside it.
            catch_all_dropped = catch_all_dropped + 1
            continue
        if kind not in allowed:
            problems.append("relationship " + str(position) + " type " + kind
                            + " is not in the vocabulary")
            continue
        evidence = str(row.get("evidence") or "").strip()
        if not evidence:
            problems.append("relationship " + str(position) + " has no evidence")
            continue
        if not evidence_in_text(evidence, text):
            evidence_rejected = evidence_rejected + 1
            problems.append("relationship " + str(position) + " evidence is not in the chunk")
            continue
        for field in row:
            if field not in ("source", "target", "type", "evidence", "fiscal_year",
                             "source_chunk_id"):
                stripped = stripped + 1
        row_year = row.get("fiscal_year")
        if row_year != fiscal_year:
            row_year = fiscal_year
            fixes.append("fiscal_year_fixed")
        row_chunk = str(row.get("source_chunk_id") or "")
        if row_chunk != chunk_id:
            row_chunk = chunk_id
            fixes.append("chunk_id_fixed")
        cleaned.append({"source": source, "target": target, "type": kind,
                        "evidence": evidence, "fiscal_year": row_year,
                        "source_chunk_id": row_chunk})
    return {"relationships": cleaned, "problems": problems, "fixes": fixes,
            "stripped": stripped, "evidence_rejected": evidence_rejected,
            "proposed": len(relationships), "catch_all_dropped": catch_all_dropped}


def judge_answer(raw_text: Any, chunk: dict, vocabulary: Dict[str, Any],
                 company: str = "") -> Dict[str, Any]:
    """Judge one answer: parse it, validate her shape, and return what would be written."""
    payload = parse_payload(raw_text)
    if payload is None:
        return {"accepted": False, "empty": False, "problems": ["no usable response text"],
                "reasons": ["no usable response text"], "fixes": [], "malformed": True,
                "entities": [], "relationships": [], "evidence_rejected": 0,
                "catch_all_dropped": 0,
                "relationships_proposed": 0, "entity_only": False}
    model_entities = check_entities(assign_canonical_ids(payload.get("entities")), vocabulary)
    headed = drop_heading_only_entities(model_entities["entities"], chunk)
    final_entities = settle_registrant(headed["entities"], chunk, company)
    mapping_entities = final_entities + headed["dropped"]
    mapped = name_relationships_to_ids(payload.get("relationships"), mapping_entities)
    dropped_ids = [str(entity.get("canonical_id") or "") for entity in headed["dropped"]]
    mapped, heading_relationships = drop_relationships_to(mapped, dropped_ids)
    mapped, loops = drop_self_loops(mapped)
    relationships = check_relationships(mapped, final_entities, chunk, vocabulary)
    problems: List[str] = []
    for problem in model_entities["problems"]:
        problems.append(problem)
    for problem in relationships["problems"]:
        problems.append(problem)
    empty = not model_entities["entities"] and not relationships["relationships"]
    reasons = []
    for problem in problems:
        reasons.append(reason_of(problem))
    fixes = relationships["fixes"]
    if model_entities["stripped"] or relationships["stripped"]:
        fixes.append("extra_field_stripped")
    final_relationships = relationships["relationships"]
    self_reference = {"resolved": 0, "dropped": 0, "loops": 0, "target": ""}
    if not problems:
        self_reference = resolve_self_references(final_entities, final_relationships,
                                                 str(chunk.get("ticker") or ""))
        final_entities = self_reference["entities"]
        final_relationships = self_reference["relationships"]
        for problem in check_registrant(final_entities, chunk, company):
            problems.append(problem)
            reasons.append(reason_of(problem))
    self_reference["loops"] = self_reference["loops"] + loops
    proposed = relationships["proposed"]
    entity_only = bool(model_entities["entities"]) and proposed == 0
    return {"accepted": not problems, "empty": empty and not problems, "problems": problems,
            "reasons": reasons, "fixes": fixes, "malformed": False,
            "catch_all_dropped": relationships.get("catch_all_dropped", 0),
            "heading_entities_dropped": len(headed["dropped"]),
            "heading_relationships_dropped": heading_relationships,
            "self_reference": self_reference,
            "entities": final_entities, "relationships": final_relationships,
            "evidence_rejected": relationships["evidence_rejected"],
            "relationships_proposed": proposed, "entity_only": entity_only}


def reason_of(problem: str) -> str:
    """A schema problem shortened to one readable reason."""
    text = " ".join(str(problem).split())
    if len(text) <= MAX_REASON_CHARS:
        return text
    return text[:MAX_REASON_CHARS] + "..."


def classify_error(error: CallFailure) -> str:
    """One word for what went wrong, because a 429, a 401 and a transport failure differ."""
    if str(error.kind) == "unusable_response":
        return "unusable_response"
    status = error.status
    if status == 429:
        return "rate_limit"
    if status == 401:
        return "auth"
    if status == 402:
        return "payment"
    if status == 404:
        return "bad_model"
    if status is not None and 400 <= status < 500:
        return "bad_request"
    if status is not None and status >= 500:
        return "server"
    if "transport" in str(error.kind):
        return "transport"
    return "other"


TRUNCATION_MARKERS = ("max completion tokens", "max_completion_tokens", "maximum output tokens",
                      "max output tokens", "max_tokens", "output was truncated",
                      "truncated to fit", "cut off at the output")
TRUNCATION_REASONS = ("length", "max_tokens", "max_output_tokens", "max_tokens_reached")


def truncated_response(result: Optional[Dict[str, Any]]) -> bool:
    """True when the provider says it stopped at the output cap rather than finishing."""
    if not isinstance(result, dict):
        return False
    return str(result.get("finish_reason") or "").strip().lower() in TRUNCATION_REASONS


def truncated_failure(info: Dict[str, Any]) -> bool:
    """True when a failed call failed because the answer was cut off at the cap."""
    if not isinstance(info, dict):
        return False
    if str(info.get("finish_reason") or "").strip().lower() in TRUNCATION_REASONS:
        return True
    text = (str(info.get("message") or "") + " " + str(info.get("body_excerpt") or "")).lower()
    for marker in TRUNCATION_MARKERS:
        if marker in text:
            return True
    return False


def limit_type(error: CallFailure) -> str:
    """Whether a 429 names a per-minute throttle or a per-day exhaustion.

    The status alone cannot tell them apart, and treating a momentary throttle as
    exhaustion shuts a healthy provider off for the whole run. So the body is read for
    the limit it names, and a retry-after long enough to be a day-scale wait counts as a
    daily limit too. With no usable signal the answer is per_minute: a wrongly retried
    call costs one request, a wrongly tripped breaker costs the run.
    """
    text = (str(error.message or "") + " " + str(error.body or "")).lower()
    for marker in LIMIT_PER_DAY_MARKERS:
        if marker in text:
            return "per_day"
    for marker in LIMIT_PER_MINUTE_MARKERS:
        if marker in text:
            return "per_minute"
    wait = error.retry_after
    if isinstance(wait, (int, float)) and float(wait) >= RETRY_AFTER_DAILY_SECONDS:
        return "per_day"
    return "per_minute"


def breaker_reason(error: CallFailure) -> str:
    """The reason a provider must stop for the rest of the run, or an empty string."""
    if error.status == 401:
        return "401 unauthorized"
    if error.status == 402:
        return "402 payment required"
    return ""


def served_model_of(result: Dict[str, Any], requested: str) -> str:
    """The model the provider says served the answer, or the requested id when it does not say."""
    for key in ("raw_envelope",):
        raw = result.get(key)
        if not isinstance(raw, str):
            continue
        try:
            envelope = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(envelope, dict):
            continue
        for field in ("modelVersion", "model"):
            value = envelope.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return requested


def token_counts(usage: Any) -> Dict[str, Optional[int]]:
    """Input and output tokens from either provider shape, never a made-up zero."""
    if not isinstance(usage, dict):
        return {"input": None, "output": None}
    prompt = usage.get("promptTokenCount")
    if prompt is None:
        prompt = usage.get("prompt_tokens")
    output = usage.get("candidatesTokenCount")
    if output is None:
        output = usage.get("completion_tokens")
    return {"input": prompt if isinstance(prompt, int) else None,
            "output": output if isinstance(output, int) else None}


def read_json_lines(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    """Every JSON object in a file, and how many lines would not parse.

    A run that is killed mid-write can leave half a line at the end of a file. One
    unreadable line must not cost a whole resumed run, and it must not be silent either,
    so the count comes back for the caller to print.
    """
    rows: List[Dict[str, Any]] = []
    bad = 0
    if not path.exists():
        return rows, bad
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad = bad + 1
                continue
            if not isinstance(row, dict):
                bad = bad + 1
                continue
            rows.append(row)
    return rows, bad


def newest_record_per_chunk(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Keep the newest record for each chunk id, and say how many older ones went.

    One file can hold two generations of the same chunk after a prompt change or a
    resumed run. Resolving both counts every entity twice and graphs an edge from a
    prompt nobody uses any more, so the last line written for a chunk is the one that
    counts. Rows without a chunk id are kept as they are.
    """
    kept: List[Dict[str, Any]] = []
    position: Dict[str, int] = {}
    skipped = 0
    for row in rows:
        chunk_id = str((row.get("metadata") or {}).get("chunk_id") or "")
        if not chunk_id:
            kept.append(row)
            continue
        if chunk_id in position:
            kept[position[chunk_id]] = row
            skipped = skipped + 1
            continue
        position[chunk_id] = len(kept)
        kept.append(row)
    return kept, skipped


def say_unreadable(path: Path, bad: int) -> None:
    """One line when a file held lines that would not parse, so it is never silent."""
    if bad <= 0:
        return
    print("  " + str(path) + ": " + str(bad) + " unreadable line(s) skipped, most likely a "
          "run that was killed mid-write")


def reserved_tokens(text: str, system_text: str = "", output_cap: int = 0) -> int:
    """What one request may cost the provider's token window, rounded up.

    The chunk alone is not the cost: the system prompt goes with every request, and a
    provider counts the answer against the same minute, so the output cap is reserved
    too. Without them the window under-counts a request by roughly two thousand tokens.
    """
    prompt = int(len(text) / CHARS_PER_TOKEN) + 1
    if system_text:
        prompt = prompt + int(len(system_text) / CHARS_PER_TOKEN) + 1
    return prompt + max(0, int(output_cap))


def backoff_seconds(attempt: int, cap: float = 30.0) -> float:
    """2 ** attempt plus a random fraction, capped, so parallel workers do not retry together."""
    delay = float(2 ** attempt) + random.random()
    if delay > cap:
        return cap
    return delay


def empty_edges() -> Dict[str, int]:
    """Every edge case at zero, so a report can show the ones that never happened."""
    edges: Dict[str, int] = {}
    for name in EDGE_CASES:
        edges[name] = 0
    return edges


def new_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    """The mutable state of one provider's pass: counters, edge cases and its breaker."""
    counters = {"chunks": 0, "attempted": 0, "cached": 0, "reused": 0, "valid": 0,
                "schema_errors": 0, "empty": 0, "retried": 0, "failed": 0, "refusals": 0,
                "waited_seconds": 0.0, "input_tokens": 0, "output_tokens": 0,
                "wall_seconds": 0.0, "by_reason": {}, "by_kind": {}, "latencies": [],
                "breaker_trips": 0, "json_object_switches": 0, "skipped_checkpoint": 0,
                "json_parsed": 0, "entities_total": 0, "relationships_total": 0,
                "reused_accepted": 0, "reused_rejected": 0, "boilerplate_records": 0,
                "generation_seconds": 0.0, "probe_requests": 0, "examples": {},
                "minute_limits": 0, "minute_streak": 0, "daily_limits": 0,
                "throttle_skips": 0, "evidence_rejected": 0, "entity_only": 0,
                "catch_all_dropped": 0,
                "heading_entities_dropped": 0, "heading_relationships_dropped": 0,
                "cache_ignored": 0, "truncated_retried": 0, "truncated_failed": 0,
                "server_errors": 0, "server_retries": 0, "probe_failures": 0,
                "server_streak": 0, "calls_accepted": 0, "calls_503": 0, "calls_429": 0,
                "calls_other_error": 0, "calls_without_record": 0, "breaker_opens": 0,
                "tail_requests": 0, "token_waits": 0, "token_wait_seconds": 0.0,
                "rpm_waits": 0, "rpm_wait_seconds": 0.0,
                "failed_examples": {}}
    return {"spec": spec, "counters": counters, "edge": empty_edges(), "slowdown": 1.0,
            "breaker": "", "skipped": False, "status": "ran", "records": 0, "requests": 0,
            "latencies": [], "probe": "not probed", "last_limit": "",
            "breaker_chunk": "", "breaker_requests": 0}


def count_reason(run: Dict[str, Any], reason: str) -> None:
    """One more answer with this reason, keeping the first example of it for the report."""
    reasons = run["counters"]["by_reason"]
    reasons[reason] = reasons.get(reason, 0) + 1


def remember_example(run: Dict[str, Any], reason: str, example: str) -> None:
    """The first concrete example behind a reason, truncated, so the report is actionable."""
    examples = run["counters"]["examples"]
    if reason in examples:
        return
    text = " ".join(str(example).split())
    if len(text) > 160:
        text = text[:160] + "..."
    examples[reason] = text


def count_kind(run: Dict[str, Any], kind: str) -> None:
    """One more failure of this kind."""
    kinds = run["counters"]["by_kind"]
    kinds[kind] = kinds.get(kind, 0) + 1


def failure_info(error: CallFailure) -> Dict[str, Any]:
    """What the provider actually sent back, small enough to print and enough to diagnose."""
    body = " ".join(str(error.body or "").split())
    return {"kind": str(error.kind), "status": error.status,
            "finish_reason": str(error.detail or "")[:80],
            "body_excerpt": body[:300], "message": str(error.message or "")[:200]}


def remember_failure(run: Dict[str, Any], kind: str, info: Dict[str, Any]) -> None:
    """The first body behind each kind of failure, so the next run names the cause."""
    examples = run["counters"]["failed_examples"]
    if kind in examples or not info:
        return
    examples[kind] = ("http " + str(info.get("status"))
                      + (", finish " + str(info.get("finish_reason"))
                         if info.get("finish_reason") else "")
                      + ", body: " + str(info.get("body_excerpt") or "(empty)")
                      + ("  " + str(info.get("message")) if info.get("message") else ""))


def slow_down(run: Dict[str, Any]) -> None:
    """Halve the provider's rate after a refusal, up to the maximum slowdown."""
    if run["slowdown"] >= MAX_SLOWDOWN:
        return
    run["slowdown"] = min(MAX_SLOWDOWN, run["slowdown"] * 2.0)


def daily_cap_reached(run: Dict[str, Any]) -> bool:
    """True when this provider's configured daily request cap is spent."""
    cap = run["spec"].get("daily_request_cap")
    if cap is None:
        return False
    return run["requests"] >= int(cap)
