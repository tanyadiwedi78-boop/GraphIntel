"""The filing company's name for one chunk, read from configs/companies.json.

The model names the registrant as it likes: Apple Inc. in one answer, AAPL in the next.
The config already knows which ticker is which company, so the registrant can be found
by name and given one id, the slug of the ticker, in every record.
"""
import json
from pathlib import Path
from typing import Any, Dict, Optional

COMPANIES_PATH = Path(__file__).resolve().parents[2] / "configs" / "companies.json"
LEGAL_SUFFIXES = ("incorporated", "corporation", "company", "holdings", "limited", "group",
                  "corp", "inc", "plc", "ltd", "llc", "lp", "nv", "ag", "sa", "co")
_CACHE: Dict[str, str] = {}


def name_key(text: str) -> str:
    """A company name as it is compared: lower case, no punctuation, no legal suffix."""
    words = str(text).lower().replace(",", " ").replace(".", " ").split()
    while words and words[-1] in LEGAL_SUFFIXES:
        words = words[:-1]
    return " ".join(words)


def read_names(path: Path) -> Dict[str, str]:
    """Ticker and cik to the company's name, from one config file."""
    names: Dict[str, str] = {}
    try:
        rows = json.loads(path.read_text(encoding="utf-8")).get("companies") or []
    except (OSError, ValueError):
        return names
    for row in rows:
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        ticker = str(row.get("ticker") or "").strip().upper()
        cik = str(row.get("cik") or "").strip()
        if ticker:
            names["ticker:" + ticker] = name
        if cik:
            names["cik:" + cik] = name
    return names


def load_names(path: Optional[Path] = None) -> Dict[str, str]:
    """The config's names, read once unless a path is given."""
    if path is not None:
        return read_names(Path(path))
    if not _CACHE:
        _CACHE.update(read_names(COMPANIES_PATH))
    return _CACHE


def name_for(chunk: Dict[str, Any], path: Optional[Path] = None) -> str:
    """The filing company's name for one chunk, by ticker first, then cik."""
    names = load_names(path)
    ticker = str(chunk.get("ticker") or "").strip().upper()
    if ticker and ("ticker:" + ticker) in names:
        return names["ticker:" + ticker]
    cik = str(chunk.get("cik") or "").strip()
    if cik and ("cik:" + cik) in names:
        return names["cik:" + cik]
    return ""
