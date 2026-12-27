"""Step 04 of the extraction phase: resolve mentions into the entities the graph will hold.

Extraction writes one entity per chunk, so the same company from ten filings is ten
entities. This step collapses them, following architecture.md: normalise the name,
block the candidates so this is never an all-pairs comparison, compare with local
embedding similarity above one tuned threshold, and keep every original string as an
alias. No paid endpoint is called and nothing is downloaded here: the model comes from
sentence-transformers, already installed, and its vectors are cached beside the records.

Three rules decide a merge, in this order:
1. Two mentions are only ever compared when a blocking key says they might be the same
   thing: the same normalised name, a shared distinctive token, or the same ticker and
   entity type.
2. Two mentions of different entity types are never merged, however close their vectors
   are. An ORGANIZATION does not become a REGULATION. Every such pair is counted and
   logged as a refusal, so the rule can be seen working rather than assumed.
3. Within one type, a pair merges when the cosine similarity of name plus description
   reaches SIMILARITY_THRESHOLD. Every merge is logged with both sides, the similarity
   and the blocking key that produced the pair, so a wrong merge can be found and argued
   with.

What it writes: data/extraction_phase/entities.json, one entry per cluster with the
canonical id, the canonical name, every alias, the type, the merged descriptions and the
chunk ids that mentioned it, and reports/extraction_phase/resolution.md plus .json with
the counts and the largest clusters. A 400-member cluster is the sign that the threshold
is too loose, which is why the largest clusters are printed.

Run:  python app/extraction/04_resolve.py
      python app/extraction/04_resolve.py --records data/extraction_phase/records.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.extraction.extract_answers import (newest_record_per_chunk, read_json_lines,
                                            say_unreadable, slugify)
from app.extraction.extract_prompts import load_vocabulary

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
RECORDS_PATH = DATA_DIR / "records.jsonl"
ENTITIES_PATH = DATA_DIR / "entities.json"
CACHE_PATH = DATA_DIR / "embeddings.json"
REPORT_DIR = REPO_ROOT / "reports" / "extraction_phase"
REPORT_JSON = REPORT_DIR / "resolution.json"
PAIRS_JSONL = REPORT_DIR / "resolution-pairs.jsonl"
REPORT_MARKDOWN = REPORT_DIR / "resolution.md"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Chosen so one company's name variant still merges while a shared description cannot
# pull two different companies together; tune it against her merges before a scale run.
SIMILARITY_THRESHOLD = 0.85
# A blocking key with more members than this is a common word, not evidence of a match.
MAX_BLOCK_MEMBERS = 400
MAX_LARGEST_SHOWN = 10
MAX_DESCRIPTIONS = 8
# The shortest name that may merge into a longer one by being its prefix or suffix. Two
# words is the floor: one word would let "Apple" swallow "Apple Hospitality".
MIN_VARIANT_TOKENS = 2

LEADING_ARTICLES = ("the",)
LEGAL_SUFFIXES = ("inc", "incorporated", "corp", "corporation", "ltd", "limited", "llc",
                  "plc", "co", "company", "holdings", "group", "sa", "nv", "ag", "gmbh")
STOP_TOKENS = ("the", "and", "for", "from", "with", "that", "this", "its", "our", "their")
TOKEN_PATTERN = re.compile(r"[^a-z0-9]+")

# The words a filing uses for itself. They name the issuer of that filing and nothing else:
# "we" in Alphabet's 10-K and "we" in Amazon's are different companies, so a first-person
# phrase must never be what two mentions are matched on, and must never travel on into a
# graph node's aliases. The extraction prompt puts these phrases in the registrant's aliases
# (rule 7), so they are in her records today: the guard belongs here, where the matching is.
# "the" is in the set because normalise_name cannot strip it here: "The Company" reduces to
# "the company" and then to nothing, so it comes back as its own words.
SELF_REFERENCE_WORDS = frozenset({"the", "this", "we", "our", "us", "ourselves", "it", "its",
                                  "s", "company", "companies", "registrant", "registrants",
                                  "issuer", "issuers"})


def is_self_reference(value: str) -> bool:
    """True for a phrase that names the filing's own issuer and no company in particular.

    "The Company", "we", "our", "us", "the Registrant", "the issuer" and their possessive
    forms all reduce to those words once normalise_name has run. A name that carries any
    other word ("US Foods", "Company X") is not one of them.
    """
    words = normalise_name(value).split()
    if not words:
        return False
    for word in words:
        if word not in SELF_REFERENCE_WORDS:
            return False
    return True


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """The records to read, the cache, and how many clusters to print."""
    parser = argparse.ArgumentParser(description="Resolve extracted mentions into entities.")
    parser.add_argument("--records", default=str(RECORDS_PATH), help="the records file to resolve")
    parser.add_argument("--entities", default=str(ENTITIES_PATH),
                        help="where the resolved entities are written")
    parser.add_argument("--cache", default=str(CACHE_PATH),
                        help="where the embedding vectors are cached")
    parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD,
                        help="cosine similarity a merge needs (default: "
                             + str(SIMILARITY_THRESHOLD) + ")")
    parser.add_argument("--pairs-out", default="", dest="pairs_out",
                        help="every compared pair with its similarity, for threshold review; "
                             "defaults to " + shown_path(PAIRS_JSONL))
    parser.add_argument("--top", type=int, default=MAX_LARGEST_SHOWN,
                        help="how many of the largest clusters to print (default: "
                             + str(MAX_LARGEST_SHOWN) + ")")
    return parser.parse_args(argv)


def load_records(path: Path) -> List[Dict[str, Any]]:
    """Every record line, or a clear stop when the file is missing or unreadable."""
    if not Path(path).exists():
        raise SystemExit("The records file to resolve does not exist: " + str(path)
                         + "\nRun python app/extraction/02_extract.py first.")
    records, bad = read_json_lines(Path(path))
    say_unreadable(Path(path), bad)
    return records


def normalise_name(name: str) -> str:
    """Lower case, punctuation removed, a leading article and legal suffixes dropped."""
    text = TOKEN_PATTERN.sub(" ", str(name or "").casefold())
    tokens = text.split()
    while tokens and tokens[0] in LEADING_ARTICLES:
        tokens = tokens[1:]
    while tokens and tokens[-1] in LEGAL_SUFFIXES:
        tokens = tokens[:-1]
    if not tokens:
        # A name made only of punctuation or a suffix keeps its text, so it is not lost.
        return " ".join(text.split())
    return " ".join(tokens)


def distinctive_tokens(normalised: str) -> List[str]:
    """The tokens of a normalised name that can carry a block on their own."""
    tokens = []
    for token in normalised.split():
        if len(token) < 4:
            continue
        if token in STOP_TOKENS:
            continue
        tokens.append(token)
    return tokens


def mentions_of(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One mention per entity per record, carrying what resolution needs to decide."""
    mentions = []
    for record in records:
        metadata = record.get("metadata") or {}
        chunk_id = str(metadata.get("chunk_id") or "")
        ticker = str(metadata.get("company_ticker") or "")
        for entity in record.get("entities") or []:
            name = str(entity.get("canonical_name") or "").strip()
            kind = str(entity.get("type") or "").strip()
            if not name or not kind:
                continue
            normalised = normalise_name(name)
            aliases: List[str] = []
            dropped = 0
            for alias in entity.get("aliases") or []:
                text = str(alias)
                if is_self_reference(text):
                    dropped = dropped + 1
                    continue
                aliases.append(text)
            mentions.append({"chunk_id": chunk_id, "ticker": ticker,
                             "record_id": str(entity.get("canonical_id") or ""),
                             "name": name, "normalised": normalised, "type": kind,
                             "description": str(entity.get("description") or "").strip(),
                             "aliases": aliases, "self_reference": is_self_reference(name),
                             "self_reference_aliases_dropped": dropped,
                             "mention_id": chunk_id + "|" + str(entity.get("canonical_id") or "")})
    return mentions


def blocking_keys(mention: Dict[str, Any]) -> List[str]:
    """The keys that make two mentions candidates for a comparison."""
    if mention.get("self_reference"):
        # No name and no token key: a phrase that means "this filing's issuer" says nothing
        # about identity, and blocking on it is exactly how two companies' "The Company"
        # mentions end up in one block and merge into one node. Only the ticker key remains,
        # so such a mention can still meet its own company's entities.
        if mention["ticker"]:
            return ["ticker:" + mention["ticker"] + "|" + mention["type"]]
        return []
    keys = ["name:" + mention["normalised"]]
    for token in distinctive_tokens(mention["normalised"]):
        keys.append("token:" + token)
    if mention["ticker"]:
        # A ticker says these mentions came from filings about the same registrant; the
        # entity type stays in the key, because two types are never compared anyway.
        keys.append("ticker:" + mention["ticker"] + "|" + mention["type"])
    return keys


def block_members(mentions: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    """Blocking key -> the positions of its members, in first-seen order."""
    blocks: Dict[str, List[int]] = {}
    for position, mention in enumerate(mentions):
        for key in blocking_keys(mention):
            blocks.setdefault(key, []).append(position)
    return blocks


def candidate_pairs(mentions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Every pair the blocks put together, with the key that first put it there.

    A block with more members than MAX_BLOCK_MEMBERS is skipped and counted: a key that
    half the corpus shares says nothing about identity and would make this quadratic.
    """
    blocks = block_members(mentions)
    pairs: Dict[Tuple[int, int], str] = {}
    skipped = 0
    compared = 0
    for key in blocks:
        members = blocks[key]
        if len(members) > MAX_BLOCK_MEMBERS:
            skipped = skipped + 1
            continue
        for left_at in range(len(members)):
            for right_at in range(left_at + 1, len(members)):
                pair = (members[left_at], members[right_at])
                compared = compared + 1
                if pair not in pairs:
                    pairs[pair] = key
    used = {"name": 0, "token": 0, "ticker": 0}
    for key in blocks:
        if len(blocks[key]) > MAX_BLOCK_MEMBERS:
            continue
        name = key.split(":", 1)[0]
        used[name] = used.get(name, 0) + 1
    return {"pairs": pairs, "keys_used": used, "keys_skipped": skipped,
            "pairs_compared": len(pairs), "pairs_seen": compared}


def mention_text(mention: Dict[str, Any]) -> str:
    """What gets embedded: the canonical name and the description, nothing else."""
    if mention["description"]:
        return mention["name"] + ". " + mention["description"]
    return mention["name"]


def text_key(text: str) -> str:
    """The cache key for one piece of text under one model."""
    digest = hashlib.sha256()
    digest.update(MODEL_NAME.encode("utf-8"))
    digest.update(b"\n")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def load_cache(path: Path) -> Dict[str, List[float]]:
    """The cached vectors, or an empty cache when the file is absent or unreadable."""
    if not Path(path).exists():
        return {}
    try:
        loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError:
        return {}
    if not isinstance(loaded, dict):
        return {}
    return loaded


def save_cache(path: Path, cache: Dict[str, List[float]]) -> None:
    """Write the vectors beside the records, so a re-run does not embed them again."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cache) + "\n", encoding="utf-8")


def load_encoder() -> Tuple[Optional[Callable[[List[str]], List[List[float]]]], str]:
    """The local sentence-transformers encoder, or the reason there is none.

    The library is named in the message on purpose: a silent fall back to name-only
    matching would look like resolution while doing almost none of it.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None, ("sentence-transformers is not installed in this environment. "
                      "Install it with: pip install sentence-transformers")
    try:
        model = SentenceTransformer(MODEL_NAME, device="cpu")
    except Exception as error:
        return None, ("the local model " + MODEL_NAME + " could not load ("
                      + type(error).__name__ + "). The first use downloads it once, "
                      "about 90 MB; run it once with a connection available.")

    def encode(texts: List[str]) -> List[List[float]]:
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                               show_progress_bar=False)
        return vectors.tolist()

    return encode, ""


def embed_mentions(mentions: List[Dict[str, Any]], cache_path: Path,
                   encoder: Callable[[List[str]], List[List[float]]]) -> Dict[str, Any]:
    """A vector per mention, embedding only the text that is not in the cache yet."""
    cache = load_cache(cache_path)
    wanted: List[str] = []
    wanted_keys: List[str] = []
    keys: List[str] = []
    for mention in mentions:
        text = mention_text(mention)
        key = text_key(text)
        keys.append(key)
        if key in cache or key in wanted_keys:
            continue
        wanted_keys.append(key)
        wanted.append(text)
    if wanted:
        vectors = encoder(wanted)
        if len(vectors) != len(wanted):
            raise SystemExit("The embedding model returned " + str(len(vectors))
                             + " vectors for " + str(len(wanted)) + " texts.")
        for position, key in enumerate(wanted_keys):
            cache[key] = list(vectors[position])
        save_cache(cache_path, cache)
    by_mention: List[List[float]] = []
    for key in keys:
        by_mention.append(cache[key])
    return {"vectors": by_mention, "embedded": len(wanted), "cached": len(keys) - len(wanted)}


def cosine(left: List[float], right: List[float]) -> float:
    """Cosine similarity, zero when either vector has no length."""
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for index in range(len(left)):
        dot = dot + left[index] * right[index]
        left_norm = left_norm + left[index] * left[index]
        right_norm = right_norm + right[index] * right[index]
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def find_root(parents: Dict[int, int], position: int) -> int:
    """The cluster a mention belongs to, with the path compressed as it is walked."""
    root = position
    while parents[root] != root:
        root = parents[root]
    while parents[position] != root:
        parents[position], position = root, parents[position]
    return root


def merge_clusters(parents: Dict[int, int], left: int, right: int) -> bool:
    """Join two clusters, and say whether they were already the same one."""
    left_root = find_root(parents, left)
    right_root = find_root(parents, right)
    if left_root == right_root:
        return False
    parents[right_root] = left_root
    return True


def same_ticker(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    """True when both mentions come from filings of the same company."""
    ticker = str(left.get("ticker") or "").strip().lower()
    if not ticker:
        return False
    return ticker == str(right.get("ticker") or "").strip().lower()


def same_identity(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    """True when the mentions agree on name, type and issuer, without asking the vectors.

    The same normalised name, the same entity type and the same filing company is a
    stronger statement than a cosine above a threshold: it is the same words about the
    same issuer. Without a ticker it is not proof, so the vectors still decide there.
    """
    if left["type"] != right["type"]:
        return False
    if not left["normalised"] or left["normalised"] != right["normalised"]:
        return False
    return same_ticker(left, right)


def is_name_variant(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
    """True when one name is the other with words added on one end.

    "COVID-19" and "COVID-19 pandemic" are the same idea written twice, and leaving them
    apart splits every edge that mentions it. The shorter name must be at least two words,
    so a single word never swallows a longer name that merely starts with it, and the two
    must share the type and the filing company.
    """
    if left["type"] != right["type"]:
        return False
    if not same_ticker(left, right):
        return False
    left_tokens = left["normalised"].split()
    right_tokens = right["normalised"].split()
    if not left_tokens or not right_tokens or left_tokens == right_tokens:
        return False
    if len(left_tokens) < len(right_tokens):
        shorter, longer = left_tokens, right_tokens
    else:
        shorter, longer = right_tokens, left_tokens
    if len(shorter) < MIN_VARIANT_TOKENS:
        return False
    return longer[:len(shorter)] == shorter or longer[-len(shorter):] == shorter


def pair_row(left: Dict[str, Any], right: Dict[str, Any], similarity: float,
             blocking_key: str) -> Dict[str, Any]:
    """One compared pair as the threshold review needs to see it.

    settled_by says which rule decided the pair, so a sweep can move only the pairs the
    vector decides: the name, type and ticker rules merge whatever the threshold is.
    """
    return {"left": left["name"], "right": right["name"],
            "left_type": left["type"], "right_type": right["type"],
            "left_chunk": left["chunk_id"], "right_chunk": right["chunk_id"],
            "similarity": round(similarity, 4), "blocking_key": blocking_key,
            "settled_by": ""}


def resolve_mentions(mentions: List[Dict[str, Any]], vectors: List[List[float]],
                     threshold: float) -> Dict[str, Any]:
    """Cluster the mentions, logging every merge and every merge the type rule refused."""
    pairs = candidate_pairs(mentions)
    parents: Dict[int, int] = {}
    for position in range(len(mentions)):
        parents[position] = position
    merges: List[Dict[str, Any]] = []
    refusals: List[Dict[str, Any]] = []
    above_threshold = 0
    compared: List[Dict[str, Any]] = []
    for pair in sorted(pairs["pairs"]):
        left = pair[0]
        right = pair[1]
        similarity = cosine(vectors[left], vectors[right])
        key = pairs["pairs"][pair]
        row = pair_row(mentions[left], mentions[right], similarity, key)
        compared.append(row)
        if mentions[left]["type"] != mentions[right]["type"]:
            row["settled_by"] = "different type"
            if similarity >= threshold:
                refusals.append({"left": mentions[left]["name"],
                                 "right": mentions[right]["name"],
                                 "left_type": mentions[left]["type"],
                                 "right_type": mentions[right]["type"],
                                 "similarity": round(similarity, 4), "blocking_key": key,
                                 "rule": "different entity types are never merged"})
            continue
        if ((mentions[left].get("self_reference") or mentions[right].get("self_reference"))
                and not same_ticker(mentions[left], mentions[right])):
            row["settled_by"] = "self-reference"
            if similarity >= threshold:
                refusals.append({"left": mentions[left]["name"],
                                 "right": mentions[right]["name"],
                                 "left_type": mentions[left]["type"],
                                 "right_type": mentions[right]["type"],
                                 "similarity": round(similarity, 4), "blocking_key": key,
                                 "rule": "a first-person name is never a match across companies"})
            continue
        if is_name_variant(mentions[left], mentions[right]):
            # The same idea written with one word more, in the same company's filings.
            row["settled_by"] = "name variant"
            joined = merge_clusters(parents, left, right)
            if joined:
                above_threshold = above_threshold + 1
                merges.append({"left": mentions[left]["name"],
                               "right": mentions[right]["name"],
                               "left_chunk": mentions[left]["chunk_id"],
                               "right_chunk": mentions[right]["chunk_id"],
                               "type": mentions[left]["type"],
                               "similarity": round(similarity, 4),
                               "blocking_key": key,
                               "rule": "one name is the other with words added"})
            continue
        if same_identity(mentions[left], mentions[right]):
            # The name and the issuer already agree, so a description written in another
            # chunk must not keep the same company apart as two nodes in the graph.
            row["settled_by"] = "identity"
            joined = merge_clusters(parents, left, right)
            if joined:
                above_threshold = above_threshold + 1
                merges.append({"left": mentions[left]["name"],
                               "right": mentions[right]["name"],
                               "left_chunk": mentions[left]["chunk_id"],
                               "right_chunk": mentions[right]["chunk_id"],
                               "type": mentions[left]["type"],
                               "similarity": round(similarity, 4),
                               "blocking_key": key,
                               "rule": "same normalised name, type and ticker"})
            continue
        if similarity < threshold:
            continue
        row["settled_by"] = "similarity"
        above_threshold = above_threshold + 1
        joined = merge_clusters(parents, left, right)
        if not joined:
            continue
        merges.append({"left": mentions[left]["name"], "right": mentions[right]["name"],
                       "left_chunk": mentions[left]["chunk_id"],
                       "right_chunk": mentions[right]["chunk_id"],
                       "type": mentions[left]["type"], "similarity": round(similarity, 4),
                       "blocking_key": key, "rule": "cosine similarity above the threshold"})
    ticker_merges = merge_ticker_mentions(mentions, parents)
    for merge in ticker_merges:
        merges.append(merge)
    exact = 0
    variants = 0
    for merge in merges:
        if merge["rule"] == "same normalised name, type and ticker":
            exact = exact + 1
        if merge["rule"] == "one name is the other with words added":
            variants = variants + 1
    return {"parents": parents, "merges": merges, "refusals": refusals,
            "compared": compared, "blocking": pairs, "pairs_above_threshold": above_threshold,
            "exact_name_merges": exact, "variant_merges": variants,
            "ticker_merges": len(ticker_merges)}


def merge_ticker_mentions(mentions: List[Dict[str, Any]],
                          parents: Dict[int, int]) -> List[Dict[str, Any]]:
    """A mention named after its own filing's ticker is the registrant, not a new company.

    Her graph carried AAPL and Apple Inc. as two ORGANIZATION nodes, so every edge landed
    on whichever one its chunk happened to name. A ticker mention joins the largest
    cluster of that company, chosen by mention count and then by name, so the same input
    always produces the same graph.
    """
    groups: Dict[Tuple[str, str], List[int]] = {}
    for position, mention in enumerate(mentions):
        ticker = str(mention.get("ticker") or "").strip().lower()
        if not ticker:
            continue
        groups.setdefault((ticker, mention["type"]), []).append(position)
    merges: List[Dict[str, Any]] = []
    for key in sorted(groups):
        members = groups[key]
        ticker_name = slugify(key[0])
        named: List[int] = []
        others: List[int] = []
        for position in members:
            if mentions[position]["normalised"] == ticker_name:
                named.append(position)
            else:
                others.append(position)
        if not named or not others:
            continue
        sizes: Dict[int, int] = {}
        for position in others:
            root = find_root(parents, position)
            sizes[root] = sizes.get(root, 0) + 1
        anchor = -1
        best_size = -1
        best_name = ""
        for root in sorted(sizes):
            name = mentions[root]["name"]
            if sizes[root] > best_size or (sizes[root] == best_size and name < best_name):
                anchor = root
                best_size = sizes[root]
                best_name = name
        for position in named:
            if not merge_clusters(parents, anchor, position):
                continue
            merges.append({"left": mentions[anchor]["name"],
                           "right": mentions[position]["name"],
                           "left_chunk": mentions[anchor]["chunk_id"],
                           "right_chunk": mentions[position]["chunk_id"],
                           "type": mentions[position]["type"], "similarity": None,
                           "blocking_key": "ticker:" + key[0],
                           "rule": "the ticker names the filing company"})
    return merges


def canonical_name_of(members: List[Dict[str, Any]]) -> str:
    """The name the most mentions used, then the shortest, so a re-run picks the same one."""
    counts: Dict[str, int] = {}
    for mention in members:
        counts[mention["name"]] = counts.get(mention["name"], 0) + 1
    best = ""
    for name in sorted(counts):
        if not best:
            best = name
            continue
        if counts[name] > counts[best]:
            best = name
            continue
        if counts[name] == counts[best] and len(name) < len(best):
            best = name
    return best


def build_clusters(mentions: List[Dict[str, Any]], parents: Dict[int, int]) -> List[Dict[str, Any]]:
    """One entry per cluster: id, name, type, aliases, descriptions and the chunks it came from."""
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for position in range(len(mentions)):
        root = find_root(parents, position)
        grouped.setdefault(root, []).append(mentions[position])
    clusters = []
    used_ids: Dict[str, int] = {}
    for root in sorted(grouped):
        members = grouped[root]
        name = canonical_name_of(members)
        kind = members[0]["type"]
        canonical_id = slugify(name)
        if canonical_id in used_ids:
            # Two clusters can share a name and differ only by type; the type keeps the ids apart.
            canonical_id = canonical_id + "_" + kind.casefold()
        used_ids[canonical_id] = used_ids.get(canonical_id, 0) + 1
        aliases: List[str] = []
        descriptions: List[str] = []
        chunk_ids: List[str] = []
        mentioned: List[Dict[str, str]] = []
        for mention in members:
            if (mention["name"] != name and not is_self_reference(mention["name"])
                    and mention["name"] not in aliases):
                aliases.append(mention["name"])
            for alias in mention["aliases"]:
                if is_self_reference(alias):
                    continue
                if alias and alias != name and alias not in aliases:
                    aliases.append(alias)
            if mention["description"] and mention["description"] not in descriptions:
                if len(descriptions) < MAX_DESCRIPTIONS:
                    descriptions.append(mention["description"])
            if mention["chunk_id"] and mention["chunk_id"] not in chunk_ids:
                chunk_ids.append(mention["chunk_id"])
            mentioned.append({"chunk_id": mention["chunk_id"],
                              "record_id": mention["record_id"],
                              "name": mention["name"]})
        clusters.append({"canonical_id": canonical_id, "canonical_name": name, "type": kind,
                         "aliases": aliases, "descriptions": descriptions,
                         "chunk_ids": sorted(chunk_ids), "mentions": mentioned,
                         "mention_count": len(members)})
    clusters.sort(key=cluster_order)
    return clusters


def cluster_order(row: Dict[str, Any]) -> Tuple[int, str]:
    """Largest clusters first, then by id, so the file reads the same on every run."""
    return (-row["mention_count"], row["canonical_id"])


def build_report(records: int, mentions: List[Dict[str, Any]], clusters: List[Dict[str, Any]],
                 resolution: Dict[str, Any], embedded: Dict[str, int],
                 threshold: float) -> Dict[str, Any]:
    """The counts a reader checks before trusting the clusters."""
    merges_by_rule: Dict[str, int] = {}
    for merge in resolution["merges"]:
        kind = merge["blocking_key"].split(":", 1)[0]
        merges_by_rule[kind] = merges_by_rule.get(kind, 0) + 1
    largest = []
    for cluster in clusters[:MAX_LARGEST_SHOWN]:
        largest.append({"canonical_id": cluster["canonical_id"],
                        "canonical_name": cluster["canonical_name"],
                        "type": cluster["type"], "mentions": cluster["mention_count"]})
    return {"step": "04_resolve", "built_at": datetime.now(timezone.utc).isoformat(),
            "model": MODEL_NAME, "threshold": threshold,
            "records": records, "mentions": len(mentions), "clusters": len(clusters),
            "merges": len(resolution["merges"]), "merges_by_blocking_key": merges_by_rule,
            "exact_name_merges": resolution.get("exact_name_merges", 0),
            "variant_merges": resolution.get("variant_merges", 0),
            "ticker_merges": resolution.get("ticker_merges", 0),
            "merges_refused_by_type_rule": len(resolution["refusals"]),
            "self_reference_mentions": len([m for m in mentions if m.get("self_reference")]),
            "self_reference_aliases_dropped": sum(m.get("self_reference_aliases_dropped", 0)
                                                  for m in mentions),
            "self_reference_refusals": len([r for r in resolution["refusals"]
                                            if r.get("rule", "").startswith("a first-person")]),
            "blocking_keys": resolution["blocking"]["keys_used"],
            "blocking_keys_skipped": resolution["blocking"]["keys_skipped"],
            "pairs_compared": resolution["blocking"]["pairs_compared"],
            "pairs_above_threshold": resolution["pairs_above_threshold"],
            "embedded_texts": embedded["embedded"], "cached_vectors": embedded["cached"],
            "largest_clusters": largest,
            "merges_log": resolution["merges"][:200],
            "refusals_log": resolution["refusals"][:200]}


def markdown_report(report: Dict[str, Any]) -> str:
    """The report as a file a reader can check the numbers in."""
    lines = ["# Entity resolution", ""]
    lines.append("Model " + report["model"] + ", threshold " + str(report["threshold"])
                 + ". Only pairs a blocking key put together were compared, and two mentions "
                   "of different entity types were never merged.")
    lines.append("")
    lines.append("| number | value |")
    lines.append("| --- | --- |")
    lines.append("| records read | " + str(report["records"]) + " |")
    lines.append("| mentions | " + str(report["mentions"]) + " |")
    lines.append("| clusters | " + str(report["clusters"]) + " |")
    lines.append("| merges | " + str(report["merges"]) + " |")
    lines.append("| merges on the name, type and ticker alone | "
                 + str(report.get("exact_name_merges", 0)) + " |")
    lines.append("| merges where one name is the other with words added | "
                 + str(report.get("variant_merges", 0)) + " |")
    lines.append("| merges of a ticker into its company | "
                 + str(report.get("ticker_merges", 0)) + " |")
    lines.append("| merges refused by the type rule | "
                 + str(report["merges_refused_by_type_rule"]) + " |")
    lines.append("| pairs compared | " + str(report["pairs_compared"]) + " |")
    lines.append("| pairs above the threshold | " + str(report["pairs_above_threshold"]) + " |")
    lines.append("| blocking keys used | " + str(report["blocking_keys"]) + " |")
    lines.append("| blocking keys skipped, too large | "
                 + str(report["blocking_keys_skipped"]) + " |")
    lines.append("| texts embedded this run | " + str(report["embedded_texts"]) + " |")
    lines.append("| vectors reused from the cache | " + str(report["cached_vectors"]) + " |")
    lines.append("")
    lines.append("| blocking key | merges |")
    lines.append("| --- | --- |")
    for name in sorted(report["merges_by_blocking_key"]):
        lines.append("| " + name + " | " + str(report["merges_by_blocking_key"][name]) + " |")
    lines.append("")
    lines.append("## Largest clusters")
    lines.append("")
    lines.append("| cluster | type | mentions |")
    lines.append("| --- | --- | --- |")
    for row in report["largest_clusters"]:
        lines.append("| " + row["canonical_name"] + " | " + row["type"] + " | "
                     + str(row["mentions"]) + " |")
    lines.append("")
    lines.append("## Merges, newest first, with the similarity that caused each one")
    lines.append("")
    if report["merges_log"]:
        lines.append("| left | right | type | similarity | blocking key |")
        lines.append("| --- | --- | --- | --- | --- |")
        for merge in report["merges_log"]:
            lines.append("| " + merge["left"] + " | " + merge["right"] + " | " + merge["type"]
                         + " | " + str(merge["similarity"]) + " | " + merge["blocking_key"] + " |")
    else:
        lines.append("No merge was made.")
    lines.append("")
    lines.append("## Merges the type rule refused")
    lines.append("")
    if report["refusals_log"]:
        lines.append("| left | type | right | type | similarity |")
        lines.append("| --- | --- | --- | --- | --- |")
        for refusal in report["refusals_log"]:
            lines.append("| " + refusal["left"] + " | " + refusal["left_type"] + " | "
                         + refusal["right"] + " | " + refusal["right_type"] + " | "
                         + str(refusal["similarity"]) + " |")
    else:
        lines.append("No pair reached the threshold with two different types.")
    lines.append("")
    return "\n".join(lines)


def print_summary(report: Dict[str, Any], entities_path: Path) -> None:
    """The numbers a person reads before trusting the clusters."""
    print("")
    print("Step 04: resolve entities")
    print("  " + "model".ljust(36) + report["model"])
    print("  " + "threshold".ljust(36) + str(report["threshold"]))
    print("  " + "records read".ljust(36) + str(report["records"]))
    print("  " + "mentions".ljust(36) + str(report["mentions"]))
    print("  " + "clusters".ljust(36) + str(report["clusters"]))
    print("  " + "merges".ljust(36) + str(report["merges"]))
    print("  " + "  of those, name, type and ticker".ljust(36)
          + str(report.get("exact_name_merges", 0)))
    print("  " + "  of those, one name inside the other".ljust(36)
          + str(report.get("variant_merges", 0)))
    print("  " + "  of those, a ticker into its company".ljust(36)
          + str(report.get("ticker_merges", 0)))
    print("  " + "merges refused, different types".ljust(36)
          + str(report["merges_refused_by_type_rule"]))
    print("  " + "first-person mentions".ljust(36)
          + str(report.get("self_reference_mentions", 0))
          + "   (a name like The Company, we or the registrant)")
    print("  " + "first-person aliases dropped".ljust(36)
          + str(report.get("self_reference_aliases_dropped", 0))
          + "   (they never reach a node or a match)")
    print("  " + "merges refused, first person".ljust(36)
          + str(report.get("self_reference_refusals", 0))
          + "   (across companies, whatever the vectors said)")
    print("  " + "pairs compared".ljust(36) + str(report["pairs_compared"]))
    print("  " + "pairs above the threshold".ljust(36) + str(report["pairs_above_threshold"]))
    print("  " + "blocking keys used".ljust(36) + str(report["blocking_keys"]))
    print("  " + "blocking keys skipped, too large".ljust(36)
          + str(report["blocking_keys_skipped"]))
    print("  " + "texts embedded this run".ljust(36) + str(report["embedded_texts"]))
    print("  " + "vectors reused from the cache".ljust(36) + str(report["cached_vectors"]))
    print("  largest clusters:")
    for row in report["largest_clusters"]:
        print("    " + row["canonical_name"].ljust(40) + row["type"].ljust(18)
              + str(row["mentions"]).rjust(5) + " mentions")
    print("  entities -> " + shown_path(Path(entities_path)))
    print("  report   -> " + shown_path(REPORT_MARKDOWN))


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    records = load_records(Path(args.records))
    records, older = newest_record_per_chunk(records)
    if older:
        print("  " + str(older) + " older record(s) skipped: a chunk is resolved from the "
              "newest line written for it")
    mentions = mentions_of(records)
    if not mentions:
        print("No entity was extracted, so there is nothing to resolve.")
        print("Every record in " + shown_path(Path(args.records)) + " has an empty entity list.")
        return 1
    encoder, reason = load_encoder()
    if encoder is None:
        print("Cannot embed the entity names: " + reason)
        print("Resolution needs the vectors; name-only matching would look like resolution "
              "while doing almost none of it, so nothing was written.")
        return 1
    embedded = embed_mentions(mentions, Path(args.cache), encoder)
    resolution = resolve_mentions(mentions, embedded["vectors"], args.threshold)
    clusters = build_clusters(mentions, resolution["parents"])
    report = build_report(len(records), mentions, clusters, resolution, embedded, args.threshold)
    Path(args.entities).parent.mkdir(parents=True, exist_ok=True)
    Path(args.entities).write_text(json.dumps(clusters, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    REPORT_MARKDOWN.write_text(markdown_report(report), encoding="utf-8")
    pairs_path = Path(args.pairs_out) if args.pairs_out else REPORT_DIR / PAIRS_JSONL.name
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with pairs_path.open("w", encoding="utf-8") as handle:
        for row in resolution["compared"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print_summary(report, Path(args.entities))
    print("  pairs for review -> " + shown_path(pairs_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
