"""Pure functions for the extraction phase: the chunk before the call, the answer after it.

Before a call: sanitise the text, hard-slice it, drop the chunks that cannot hold a
relationship, and recognise boilerplate so it never costs a request. After a call:
strip fences, parse, and validate her exact shape, including the evidence rule. The
model names the sentence it used and this module copies that sentence out of the chunk,
so the stored quote is a slice of the chunk and is verbatim by construction. A
relationship that breaks a rule is dropped and counted; the record it came in keeps
the entities and the relationships that did pass.

Nothing here does I/O, retries or concurrency; 02_extract.py owns those.

Run:  nothing calls this file directly; 02_extract.py imports it.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from app.extraction.company_names import name_key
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
              "schema_failure", "malformed_json", "empty_but_valid", "evidence_not_located",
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


# THE EVIDENCE LOCATOR
#
# The model does not write the quote any more. It names the sentence it used by its first
# few words, and the code copies that sentence out of the chunk itself. A stored quote is
# then a slice of the chunk, so it cannot differ from the chunk in a single character, and
# the whole class of failures where a correct answer died because the model tidied a curly
# quote or dropped a registered sign is gone by construction.
#
# Finding the sentence still has to survive the difference between the chunk's characters
# and the model's. A PDF-extracted chunk carries curly quotes, registered and trademark
# signs, non-breaking spaces, several hyphen characters, and spaced-out digits
# ("April 2 8 , 2022"). The fold below is used for finding only. Nothing it does can reach
# the stored quote, because the quote is copied from the chunk once the sentence is found.
TYPOGRAPHY_FOLD = {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
                   "\u2032": "'", "\u00b4": "'", "\u0060": "'",
                   "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"',
                   "\u2033": '"', "\u00ab": '"', "\u00bb": '"',
                   "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
                   "\u2014": "-", "\u2015": "-", "\u2212": "-", "\u2043": "-",
                   "\u00ad": "", "\u2026": "...",
                   "\u00ae": "", "\u2122": "", "\u00a9": "",
                   "\u200b": "", "\u200c": "", "\u200d": "", "\u2060": "",
                   "\ufeff": "",
                   "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
                   "\ufb04": "ffl"}
# Every Unicode space that is not U+0020 folds to one plain space: a filing's table cells
# and a model's copy of them disagree on which one they used, and the words are the same.
SPACE_FOLD = ("\u00a0", "\u1680", "\u2000", "\u2001", "\u2002", "\u2003", "\u2004",
              "\u2005", "\u2006", "\u2007", "\u2008", "\u2009", "\u200a", "\u202f",
              "\u205f", "\u3000")
for space_character in SPACE_FOLD:
    TYPOGRAPHY_FOLD[space_character] = " "
# A space before one of these, or between two digits, is what a PDF text layer produces
# and what a model tidies away, so neither side is punished for the difference.
SPACE_BEFORE_PUNCTUATION = ",.;:)%]}?!"
# The shortest locator still worth trusting. Below this a phrase is a common one, and
# finding it in the wrong sentence would attach the edge to evidence that does not state it.
MIN_ANCHOR_WORDS = 4
# A sentence longer than this is a table block or a run-on. The quote falls back to the line
# the locator sits on, and then to a word boundary under the cap, so it always stays a slice
# of the chunk.
MAX_QUOTE_CHARS = 600
SENTENCE_ENDS = ".?!"


def match_form(text: Any) -> Tuple[str, List[int]]:
    """Text as the locator compares it, with the chunk offset each folded character came from.

    The offsets are what makes the copy exact: a position found in the folded string maps
    straight back to the chunk, so the sentence is cut out of the original text rather than
    reconstructed from the folded one. Case is folded here for the same reason typography
    is: the locator only has to find the sentence, and the sentence is then copied as the
    chunk writes it, so a model that lowercases a word still lands on the right sentence
    without any chance of changing the quote.
    """
    original = str(text or "")
    folded_chars: List[str] = []
    folded_where: List[int] = []
    in_space = False
    for position, character in enumerate(original):
        replacement = TYPOGRAPHY_FOLD.get(character)
        if replacement is not None:
            if replacement == "":
                continue
            for piece in replacement:
                folded_chars.append(piece)
                folded_where.append(position)
            in_space = False
            continue
        if character.isspace():
            if in_space:
                continue
            in_space = True
            folded_chars.append(" ")
            folded_where.append(position)
            continue
        in_space = False
        folded_chars.append(character)
        folded_where.append(position)
    kept_chars: List[str] = []
    kept_where: List[int] = []
    for position, character in enumerate(folded_chars):
        if character == " ":
            before = kept_chars[-1] if kept_chars else ""
            after = folded_chars[position + 1] if position + 1 < len(folded_chars) else ""
            if after in SPACE_BEFORE_PUNCTUATION:
                continue
            if before.isdigit() and after.isdigit():
                continue
        kept_chars.append(character)
        kept_where.append(folded_where[position])
    folded = ""
    for character in kept_chars:
        lowered = character.lower()
        folded = folded + (lowered if len(lowered) == 1 else character)
    return folded, kept_where


def evidence_form(text: Any) -> str:
    """Text as the locator compares it: folded typography, one space, lower case."""
    return match_form(text)[0]


def evidence_in_text(quote: str, text: str) -> bool:
    """True when the quote appears in the chunk, after both sides are folded.

    The words, their order and their spelling must match; what is no longer punished is
    typography and spacing that the chunker or the model changed, which is what a
    PDF-extracted "April 2 8 , 2022" produces on both sides.
    """
    if not str(quote or "").strip():
        return False
    return evidence_form(quote) in evidence_form(text)


def sentence_span(text: str, start: int, end: int) -> Tuple[int, int]:
    """The whole sentence around text[start:end]: back to the last full stop, forward to the next.

    A blank line counts as a boundary as well, because a table row and the row under it are
    separate statements even when neither ends in a full stop.
    """
    begin = 0
    index = start - 1
    while index >= 0:
        character = text[index]
        if (character in SENTENCE_ENDS
                and (index + 1 >= len(text) or text[index + 1].isspace())):
            begin = index + 1
            break
        if character == "\n" and index - 1 >= 0 and text[index - 1] == "\n":
            begin = index + 1
            break
        index = index - 1
    finish = len(text)
    # Start at the last character of the locator: a locator that ends on the sentence's own
    # full stop has already found the end, and looking past it would swallow the sentence
    # that follows.
    index = max(end - 1, start)
    while index < len(text):
        character = text[index]
        if (character in SENTENCE_ENDS
                and (index + 1 >= len(text) or text[index + 1].isspace())):
            finish = index + 1
            break
        if character == "\n" and index - 1 >= 0 and text[index - 1] == "\n":
            finish = index
            break
        index = index + 1
    return begin, finish


def quoted_span(text: str, start: int, end: int) -> str:
    """The sentence around text[start:end] as the chunk writes it, cut to a readable length.

    Every branch of this returns a slice of the chunk, never a rebuilt string, which is the
    property that makes the stored quote verbatim whatever the model did.

    A sentence in this corpus never wraps inside a line: paragraphs are separated by a blank
    line, so a newline inside the sentence span means the locator sits on a table row or a
    heading, where the line is the statement. The line is used then, and the sentence
    otherwise.
    """
    begin, finish = sentence_span(text, start, end)
    quote = text[begin:finish].strip()
    if "\n" in quote:
        line_begin = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        if line_end < 0:
            line_end = len(text)
        line = text[line_begin:line_end].strip()
        if line:
            quote = line
    if len(quote) <= MAX_QUOTE_CHARS:
        return quote
    cut = text[begin:begin + MAX_QUOTE_CHARS]
    space = cut.rfind(" ")
    if space > 0:
        cut = cut[:space]
    return cut.strip()


def locate_evidence(anchor: Any, text: str) -> Dict[str, Any]:
    """The sentence the locator names, copied out of the chunk, or why it was not found.

    A locator is the first few words of the sentence. If the whole locator is not in the
    chunk, shorter prefixes of it are tried, because a model that adds a word at the end of
    a locator has still identified the right sentence, and the copy that follows is the
    chunk's own text either way. A locator that matches nowhere is a real failure: the edge
    it belongs to is dropped and the reason says the sentence was not found.
    """
    needle = evidence_form(anchor)
    if not needle:
        return {"found": False, "quote": "", "start": -1, "end": -1, "shortened": False,
                "reason": "no evidence locator was given"}
    haystack, where = match_form(text)
    candidates = [needle]
    words = needle.split(" ")
    for size in (12, 10, 8, 6, MIN_ANCHOR_WORDS):
        if MIN_ANCHOR_WORDS <= size < len(words):
            candidates.append(" ".join(words[:size]))
    position = -1
    used = needle
    for candidate in candidates:
        position = haystack.find(candidate)
        if position >= 0:
            used = candidate
            break
    if position < 0:
        return {"found": False, "quote": "", "start": -1, "end": -1, "shortened": False,
                "reason": "the sentence was not found in the chunk"}
    first = where[position]
    last = where[position + len(used) - 1] + 1
    return {"found": True, "quote": quoted_span(text, first, last), "start": first,
            "end": last, "shortened": used != needle, "reason": ""}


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
    """Validate the entity list, returning the cleaned list and every problem found.

    A repeated canonical_id is not a broken record: two names that slug to one id are a
    spelling variant of one entity, so the second is merged into the first and counted,
    rather than costing the chunk every entity and every relationship it holds.
    """
    problems: List[str] = []
    cleaned: List[Dict[str, Any]] = []
    if not isinstance(entities, list):
        return {"entities": [], "problems": ["entities is not a list"], "stripped": 0,
                "merged_duplicates": 0, "type_conflicts": 0}
    if len(entities) > MAX_ENTITIES:
        problems.append("more than " + str(MAX_ENTITIES) + " entities")
    allowed = entity_types(vocabulary)
    seen: List[str] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    merged_duplicates = 0
    type_conflicts = 0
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
            # The same id twice is one entity under two spellings. Keep the first one's
            # type, description and position, fold the second name and its aliases into
            # its aliases, and count the merge so it is never silent.
            first = by_id[canonical_id]
            if str(first.get("type") or "") != str(entity.get("type") or "").strip():
                type_conflicts = type_conflicts + 1
            merged_duplicates = merged_duplicates + 1
            if str(name) != str(first.get("canonical_name") or ""):
                add_alias(first["aliases"], name)
            duplicates_aliases = entity.get("aliases")
            if isinstance(duplicates_aliases, list):
                for alias in duplicates_aliases:
                    add_alias(first["aliases"], str(alias))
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
        entry = {"canonical_id": canonical_id, "canonical_name": name,
                 "aliases": clean_aliases, "type": kind,
                 "description": str(entity.get("description") or "").strip()}
        by_id[canonical_id] = entry
        cleaned.append(entry)
    return {"entities": cleaned, "problems": problems, "stripped": stripped,
            "merged_duplicates": merged_duplicates, "type_conflicts": type_conflicts}


def check_relationships(relationships: Any, entities: List[Dict[str, Any]], chunk: dict,
                        vocabulary: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the relationship list, dropping a bad edge and keeping the rest.

    A relationship that breaks a rule is dropped on its own and counted under the reason,
    so one wrong edge costs one edge instead of the whole chunk's work. The record-level
    problems that remain are the ones that make the list unusable as a list. Every edge
    that survives carries the sentence copied out of the chunk, never text the model wrote.
    """
    problems: List[str] = []
    cleaned: List[Dict[str, Any]] = []
    fixes: List[str] = []
    stripped = 0
    evidence_rejected = 0
    catch_all_dropped = 0
    dropped_by_reason: Dict[str, int] = {}
    dropped: List[Dict[str, Any]] = []

    def drop(position: int, reason: str) -> None:
        """One edge out, one count up, and the reason kept with the position it had."""
        dropped_by_reason[reason] = dropped_by_reason.get(reason, 0) + 1
        dropped.append({"position": position, "reason": reason})

    if not isinstance(relationships, list):
        return {"relationships": [], "problems": ["relationships is not a list"],
                "fixes": [], "stripped": 0, "evidence_rejected": 0, "proposed": 0,
                "catch_all_dropped": 0, "dropped_by_reason": {}, "dropped": [],
                "over_cap": 0}
    allowed = relationship_types(vocabulary)
    known = []
    for entity in entities:
        known.append(entity["canonical_id"])
    chunk_id = str(chunk.get("chunk_id") or "")
    fiscal_year = fiscal_year_of(chunk)
    text = str(chunk.get("text") or "")
    over_cap = 0
    for position, row in enumerate(relationships, start=1):
        if not isinstance(row, dict):
            drop(position, "the relationship is not an object")
            continue
        source = str(row.get("source") or "").strip()
        target = str(row.get("target") or "").strip()
        if source not in known:
            drop(position, "source is not an entity in this record")
            continue
        if target not in known:
            drop(position, "target is not an entity in this record")
            continue
        if source == target:
            drop(position, "points at itself")
            continue
        kind = str(row.get("type") or "").strip()
        if kind in CATCH_ALL_RELATIONSHIPS:
            # Dropped, not rejected: the edge carries no query value, and failing the whole
            # record over it would throw away the entities and the real edges beside it.
            catch_all_dropped = catch_all_dropped + 1
            continue
        if kind not in allowed:
            drop(position, "type is not in the vocabulary")
            continue
        if len(cleaned) >= MAX_RELATIONSHIPS:
            over_cap = over_cap + 1
            drop(position, "over the relationship cap")
            continue
        anchor = row.get("evidence_start")
        if anchor is None:
            # An answer from an older prompt carries the quote itself. It is read as the
            # locator, so it still lands on the sentence it names; the stored quote is the
            # chunk's own sentence either way.
            anchor = row.get("evidence")
        located = locate_evidence(anchor, text)
        if not located["found"]:
            evidence_rejected = evidence_rejected + 1
            drop(position, located["reason"])
            continue
        for field in row:
            if field not in ("source", "target", "type", "evidence", "evidence_start",
                             "fiscal_year", "source_chunk_id"):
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
                        "evidence": located["quote"], "fiscal_year": row_year,
                        "source_chunk_id": row_chunk})
    return {"relationships": cleaned, "problems": problems, "fixes": fixes,
            "stripped": stripped, "evidence_rejected": evidence_rejected,
            "proposed": len(relationships), "catch_all_dropped": catch_all_dropped,
            "dropped_by_reason": dropped_by_reason, "dropped": dropped,
            "over_cap": over_cap}


def judge_answer(raw_text: Any, chunk: dict, vocabulary: Dict[str, Any],
                 company: str = "") -> Dict[str, Any]:
    """Judge one answer: parse it, validate her shape, and return what would be written."""
    payload = parse_payload(raw_text)
    if payload is None:
        return {"accepted": False, "empty": False, "problems": ["no usable response text"],
                "reasons": ["no usable response text"], "fixes": [], "malformed": True,
                "entities": [], "relationships": [], "evidence_rejected": 0,
                "catch_all_dropped": 0, "relationships_dropped": 0,
                "dropped_by_reason": {}, "all_edges_dropped": False,
                "relationships_proposed": 0, "entity_only": False,
                "merged_duplicate_ids": 0, "duplicate_type_conflicts": 0}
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
    dropped_by_reason = dict(relationships.get("dropped_by_reason") or {})
    relationships_dropped = 0
    for reason in dropped_by_reason:
        relationships_dropped = relationships_dropped + int(dropped_by_reason[reason])
    # A record that loses every edge is still written, and this is what says so: the chunk
    # named relationships, the checks removed all of them, and the entities are still worth
    # keeping. Counted apart from a chunk that simply stated no relationship.
    all_edges_dropped = bool(proposed) and not final_relationships and not problems
    return {"accepted": not problems, "empty": empty and not problems, "problems": problems,
            "reasons": reasons, "fixes": fixes, "malformed": False,
            "catch_all_dropped": relationships.get("catch_all_dropped", 0),
            "heading_entities_dropped": len(headed["dropped"]),
            "heading_relationships_dropped": heading_relationships,
            "self_reference": self_reference,
            "entities": final_entities, "relationships": final_relationships,
            "evidence_rejected": relationships["evidence_rejected"],
            "relationships_dropped": relationships_dropped,
            "dropped_by_reason": dropped_by_reason,
            "all_edges_dropped": all_edges_dropped,
            "relationships_proposed": proposed, "entity_only": entity_only,
            "merged_duplicate_ids": int(model_entities.get("merged_duplicates") or 0),
            "duplicate_type_conflicts": int(model_entities.get("type_conflicts") or 0)}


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
                "relationships_dropped": 0, "all_edges_dropped": 0,
                "dropped_by_reason": {},
                "catch_all_dropped": 0,
                "heading_entities_dropped": 0, "heading_relationships_dropped": 0,
                "merged_duplicate_ids": 0, "duplicate_type_conflicts": 0,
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
