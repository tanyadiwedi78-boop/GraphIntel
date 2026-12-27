from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

import yaml
from bs4 import BeautifulSoup, NavigableString ,Tag

PARSER_VERSION = "p3"  # bump when block extraction or normalization changes
WHOLE_DOCUMENT = "DOCUMENT"
MIN_ITEMS_FOR_SPLIT = 3
# A real Item 1 heading sits near the front. A filing whose first heading is found past this
# share of the text lists its items in a cross-reference index instead of heading the body.
MAX_FIRST_HEADING_SHARE = 0.25
CAPTION_MAX_CHARS = 300
PAGE_FOOTER_MAX_CHARS = 60
PAGE_FOOTER_FORM = re.compile(r"^.*\|\s*\d{4}\s+form\s+(10-K|10-Q|8-K)\s*\|\s*\d+\s*$", re.IGNORECASE)
FOOTNOTE_MARKER = re.compile(r"^\s*(\(\d{1,2}\)|\([a-z]\)|[*\u2020\u2021#])\s")
# Tags a browser reads as part of the running text, and tags that end a line. Anything
# else is a block, and a block boundary is the only place a space is owed.
INLINE_TAGS = frozenset(("a", "abbr", "b", "big", "cite", "code", "em", "font", "i",
                         "mark", "q", "s", "small", "span", "strong", "sub", "sup", "u"))
LINE_BREAK_TAGS = frozenset(("br", "hr"))


class ParseError(ValueError):
    """The filing text or the section rules broke a parser assumption."""


@dataclass(frozen=True)
class Block:
    
    kind: str                       # "paragraph" or "table"
    text: str
    start: int                      # offset into the normalized text
    end: int
    header: Tuple[str, ...] = ()
    rows: Tuple[Tuple[str, ...], ...] = ()
    caption: str = ""
    footnotes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FilingSection:
    """One Item section of one filing, as offsets into normalized text."""
    item_id: str
    title_line: str
    start: int
    end: int

    def text_in(self, document: str) -> str:
        return document[self.start:self.end]


@dataclass(frozen=True)
class ParsedFiling:
    """The parse result: sections, typed blocks and the normalized text."""
    sections: Tuple[FilingSection, ...]
    blocks: Tuple[Block, ...]
    text: str

    @property
    def sectioned(self) -> bool:
        """False when the filing stayed one DOCUMENT section."""
        return not (len(self.sections) == 1 and self.sections[0].item_id == WHOLE_DOCUMENT)

    def blocks_in(self, section: FilingSection) -> Tuple[Block, ...]:
        belonging = []
        for block in self.blocks:
            if section.start <= block.start < section.end:
                belonging.append(block)
        return tuple(belonging)


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if "|" in stripped:
        return True
    return stripped.count("  ") >= 2 and not stripped.endswith((".", ",", ";", ":"))


def _table_block(
    header: Tuple[str, ...],
    rows: Tuple[Tuple[str, ...], ...],
    caption: str,
    footnotes: Tuple[str, ...],
) -> Block:
    lines = []
    if caption:
        lines.append(caption)
    if header:
        lines.append(" | ".join(header))
    for row in rows:
        lines.append(" | ".join(row))
    for footnote in footnotes:
        lines.append(footnote)
    return Block("table", "\n".join(lines), 0, 0, header, rows, caption, footnotes)


def _text_blocks(text: str) -> Tuple[Block, ...]:
    """Paragraph and fixed-width-table blocks from a plain-text filing."""
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        j = i
        if _is_table_line(lines[i]):
            while j < len(lines) and _is_table_line(lines[j]):
                j += 1
            table_rows = []
            for line in lines[i + 1:j]:
                table_rows.append((line,))
            blocks.append(_table_block((lines[i],), tuple(table_rows), "", ()))
        else:
            while j < len(lines) and lines[j].strip() and not _is_table_line(lines[j]):
                j += 1
            blocks.append(Block("paragraph", "\n".join(lines[i:j]), 0, 0))
        i = j
    return tuple(blocks)


def _clean(text: str) -> str:
    # real filings use non-breaking spaces and long space runs for alignment;
    # browsers collapse them, so evidence text should read like the page
    return re.sub(r"\s+", " ", text.replace("\xa0", " "))


def _text_of(tag: Tag) -> str:
    """The tag's text as a browser reads it: inline children joined, blocks spaced.

    get_text(" ") put a space between every text node, which is where "April 2 8 , 2022"
    came from: a date split across inline spans became a space at every split. Inline
    children now join with nothing and only a block boundary earns a space, so the
    whitespace that is in the filing survives and nothing else is invented.
    """
    pieces = []
    for child in tag.children:
        if type(child) is NavigableString:
            pieces.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        name = (child.name or "").lower()
        if name in LINE_BREAK_TAGS:
            pieces.append(" ")
            continue
        if name in INLINE_TAGS:
            pieces.append(_text_of(child))
            continue
        pieces.append(" " + _text_of(child) + " ")
    # Not stripped here: a leading space belongs to the text around it, and stripping
    # inside the recursion is what turns "April 28, 2022" back into "April 28,2022".
    return _clean("".join(pieces))


def _unwrap_layout_table(tag: Tag) -> Tag:
    current = tag
    while True:
        own_rows = [tr for tr in current.find_all("tr") if tr.find_parent("table") is current]
        if len(own_rows) != 1:
            return current
        cells = own_rows[0].find_all(["td", "th"], recursive=False)
        if len(cells) != 1:
            return current
        inner = cells[0].find("table")
        if inner is None:
            return current
        # unwrap only when the cell carries nothing but the inner table
        cell_text = _text_of(cells[0]).strip()
        inner_text = _text_of(inner).strip()
        if cell_text != inner_text:
            return current
        current = inner


def _walk(element: Tag, items: list) -> None:
    for child in element.children:
        if not isinstance(child, Tag):
            # plain text sitting directly inside a container that also holds
            # block tags (or directly under <body>) is real page text - keep
            # it. Comments, DOCTYPE and XML declarations are not page text.
            if type(child) is NavigableString:
                text = _clean(str(child)).strip()
                if text:
                    items.append(("paragraph", text))
            continue
        if child.name == "table":
            items.append(("table", _unwrap_layout_table(child)))
        elif child.find(["table", "p", "div", "h1", "h2", "h3", "h4", "h5", "h6"]):
            _walk(child, items)
        else:
            text = _text_of(child).strip()
            if text:
                items.append(("paragraph", text))


def _html_table(tag: Tag) -> Optional[Tuple[Tuple[str, ...], Tuple[Tuple[str, ...], ...]]]:
    rows = []
    for tr in tag.find_all("tr"):
        if tr.find_parent("table") is not tag:
            continue
        cell_tags = tr.find_all(["td", "th"], recursive=False)
        if not cell_tags:
            cell_tags = tr.find_all(["td", "th"])
        cells = []
        for cell_tag in cell_tags:
            cells.append(_text_of(cell_tag).strip())
        has_text = False
        for cell in cells:
            if cell:
                has_text = True
        if has_text:
            rows.append(tuple(cells))
    if not rows:
        return None
    header = rows[0]
    body = tuple(rows[1:])
    return header, body


def _associate(items: list) -> Tuple[Block, ...]:
    """Attach captions and footnotes to their tables.
        without losing the their meaning """
    blocks: list = []
    i = 0
    while i < len(items):
        kind, payload = items[i]
        if kind != "table":
            blocks.append(Block("paragraph", payload, 0, 0))
            i += 1
            continue
        parsed = _html_table(payload)
        i += 1
        if parsed is None:
            continue
        header, rows = parsed
        caption = ""
        if blocks and blocks[-1].kind == "paragraph" and len(blocks[-1].text) <= CAPTION_MAX_CHARS:
            caption = blocks.pop().text
        footnotes = []
        while i < len(items) and items[i][0] == "paragraph" and FOOTNOTE_MARKER.match(items[i][1]):
            footnotes.append(items[i][1])
            i += 1
        blocks.append(_table_block(header, rows, caption, tuple(footnotes)))
    return tuple(blocks)


def _with_offsets(blocks: Tuple[Block, ...]) -> Tuple[Tuple[Block, ...], str]:
    placed, parts, pos = [], [], 0
    for block in blocks:
        placed.append(replace(block, start=pos, end=pos + len(block.text)))
        parts.append(block.text)
        pos += len(block.text) + 2  # the "\n\n" between blocks
    return tuple(placed), "\n\n".join(parts)


def _drop_page_furniture(blocks: Tuple[Block, ...]) -> Tuple[Block, ...]:
    """Remove only explicit running page footers that name the form
    ("... | 2023 Form 10-K | 19"). Bare numbers, bullets and everything
    else are kept - they can be real content."""
    kept = []
    for b in blocks:
        if b.kind == "paragraph":
            if len(b.text) <= PAGE_FOOTER_MAX_CHARS and PAGE_FOOTER_FORM.search(b.text):
                continue
        kept.append(b)
    return tuple(kept)


def to_blocks(raw: str, suffix: str) -> Tuple[Tuple[Block, ...], str]:
    """Typed blocks and the normalized text from one raw filing body."""
    if suffix in {".htm", ".html"}:
        # some filings start with an XML declaration; they are still HTML
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            soup = BeautifulSoup(raw, "lxml")
        # real filings hide XBRL metadata in ix: tags; it is machine data, not page text
        for junk in soup.find_all(re.compile(r"^ix:(header|hidden|references|resources)$")):
            junk.decompose()
        items: list = []
        _walk(soup.body or soup, items)
        blocks = _drop_page_furniture(_associate(items))
    else:
        blocks = _text_blocks(raw)
    return _with_offsets(blocks)


def load_section_rules(path: Path) -> Mapping[str, Sequence[str]]:
    """Read configs/filing_sections.yaml into {form: [item ids]}."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ParseError(f"section rules not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ParseError(f"section rules are not valid YAML: {exc}") from None
    try:
        forms = raw["forms"]
    except (AttributeError, TypeError, KeyError):
        raise ParseError('section rules need a "forms" mapping with an "items" list per form') from None
    rules = {}
    for form, rule in forms.items():
        item_ids = []
        for item in rule.get("items") or ():
            item_ids.append(str(item))
        rules[str(form)] = tuple(item_ids)
    return rules


def load_chunking_version(path: Path) -> str:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ParseError(f"section rules not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ParseError(f"section rules are not valid YAML: {exc}") from None
    return str((raw.get("chunking") or {}).get("version", "v1"))


def _section_start(section: FilingSection) -> int:
    """Sort key for sections: where the section begins in the text."""
    return section.start


def _headings_cover_document(sections: Sequence[FilingSection], text_length: int) -> bool:
    """True when the first heading is early enough for the headings to be section starts.

    Intel's 10-K is the case this guards: it writes the body as prose with no Item headings
    and lists the items once in a cross-reference index at the end, so every heading the
    detector finds sits in the last percent of the filing. Splitting there would leave almost
    the whole document outside every section and silently drop it."""
    if text_length == 0:
        return False
    first_start = sections[0].start
    return first_start <= text_length * MAX_FIRST_HEADING_SHARE


def _heading_pattern(item_id: str) -> "re.Pattern":
    # Matches a line like "Item 1A. Risk Factors" or "ITEM 7. MANAGEMENT'S..."
    return re.compile(rf"^\s*item\s+{re.escape(item_id)}[\s.:)\-\u2014]", re.IGNORECASE | re.MULTILINE)


def detect_sections(text: str, item_ids: Sequence[str]) -> Tuple[FilingSection, ...]:
    
    found = []
    for item_id in item_ids:
        matches = list(_heading_pattern(item_id).finditer(text))
        if not matches:
            continue
        last = matches[-1]
        line_end = text.find("\n", last.start())
        if line_end == -1:
            line_end = len(text)
        title_line = text[last.start():line_end].strip()
        found.append(FilingSection(item_id, title_line, last.start(), -1))
    if len(found) < MIN_ITEMS_FOR_SPLIT:
        return ()
    found.sort(key=_section_start)
    if not _headings_cover_document(found, len(text)):
        return ()
    sections = []
    for index, section in enumerate(found):
        if index + 1 < len(found):
            end = found[index + 1].start
        else:
            end = len(text)
        sections.append(FilingSection(section.item_id, section.title_line, section.start, end))
    return tuple(sections)


def parse_filing(raw: str, suffix: str, form: str, section_rules: Mapping[str, Sequence[str]]) -> ParsedFiling:
    
    
    blocks, text = to_blocks(raw, suffix)
    sections = detect_sections(text, section_rules.get(form, ()))
    if not sections:
        sections = (FilingSection(WHOLE_DOCUMENT, f"{form} (whole document)", 0, len(text)),)
    else:
        # snap each section start to the block holding its heading, so no
        # block is ever split between two sections
        snapped = []
        for section in sections:
            for block in blocks:
                if block.start <= section.start < block.end:
                    section = FilingSection(section.item_id, section.title_line, block.start, section.end)
                    break
            snapped.append(section)
        with_ends = []
        for i, section in enumerate(snapped):
            if i + 1 < len(snapped):
                end = snapped[i + 1].start
            else:
                end = len(text)
            with_ends.append(FilingSection(section.item_id, section.title_line, section.start, end))
        sections = tuple(with_ends)
    return ParsedFiling(sections, blocks, text)
