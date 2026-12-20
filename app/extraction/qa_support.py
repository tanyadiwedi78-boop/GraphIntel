"""Shared pieces for the question-answer path: steps 09, 10 and 11.

Three steps need the same four things: the records and the chunk text, one embedding
call to Gemini, the cosine arithmetic, and one call to the answer model. They live here
so each numbered file stays short and there is one place to change a setting.

Nothing here writes to Neo4j, nothing touches the 58 records, and nothing here calls a
paid model: the embedding model and the answer model are both free-tier.

Settings live in configs/qa.yaml. Paths live here, derived from the repository root, so
a checkout in another folder works without editing anything.

Why the embedding model id is not guessed: a wrong id fails every call, and the vectors
of two different embedding models cannot be compared. The id and the two task types are
in the settings file with the page they came from and the day they were read.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import yaml

from app.extraction.backend_config import BackendConfigError, load_backend_config
from app.extraction.extract_answers import newest_record_per_chunk, read_json_lines
from app.extraction.extract_client import Client
from app.extraction.providers import CallFailure

DATA_DIR = REPO_ROOT / "data" / "extraction_phase"
RECORDS_PATH = DATA_DIR / "records.jsonl"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
VECTORS_PATH = DATA_DIR / "chunk_embeddings.json"
QA_CONFIG_PATH = REPO_ROOT / "configs" / "qa.yaml"
BACKEND_CONFIG_PATH = REPO_ROOT / "configs" / "backend.yaml"
ENV_PATH = REPO_ROOT / ".env"

EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/"

# What the settings file holds when a key is missing, so a short config still runs.
DEFAULT_SETTINGS: Dict[str, Any] = {
    "embedding_model": "gemini-embedding-001",
    "document_task": "RETRIEVAL_DOCUMENT",
    "query_task": "RETRIEVAL_QUERY",
    "top_k": 5,
    "temperature": 0.0,
    "max_output_tokens": 700,
    "attempts": 3,
    "retry_seconds": 5.0,
}


def shown_path(path: Path) -> str:
    """A path as it reads from the repository root, or in full when it is elsewhere."""
    try:
        return str(Path(path).relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_env_file(path: Path = None) -> None:
    """Read .env into the environment, leaving anything already set alone."""
    env_path = Path(path) if path is not None else ENV_PATH
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(env_path, override=False)


def load_settings(path: Path = None) -> Dict[str, Any]:
    """The settings file, with the defaults filling anything it does not name."""
    config_path = Path(path) if path is not None else QA_CONFIG_PATH
    settings = dict(DEFAULT_SETTINGS)
    if not config_path.exists():
        return settings
    try:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise SystemExit("configs/qa.yaml is not valid YAML: " + str(error)) from None
    if not isinstance(loaded, dict):
        return settings
    for key, value in loaded.items():
        if value is not None:
            settings[str(key)] = value
    return settings


def gemini_key() -> str:
    """The Gemini key from the environment, or an empty string with nothing guessed."""
    return os.environ.get("GEMINI_API_KEY", "").strip()


def newest_records(path: Path = None) -> Tuple[List[Dict[str, Any]], int]:
    """The newest record per chunk id, and how many older lines were skipped."""
    records_path = Path(path) if path is not None else RECORDS_PATH
    if not records_path.exists():
        raise SystemExit("No records at " + shown_path(records_path) + ".\n"
                         "Run python app/extraction/02_extract.py first.")
    rows, bad = read_json_lines(records_path)
    if bad:
        print("  " + str(bad) + " unreadable line(s) in " + shown_path(records_path))
    kept, older = newest_record_per_chunk(rows)
    return kept, older


def chunk_texts(path: Path = None) -> Dict[str, str]:
    """Every chunk's text by chunk id, which is what gets embedded."""
    chunks_path = Path(path) if path is not None else CHUNKS_PATH
    texts: Dict[str, str] = {}
    if not chunks_path.exists():
        return texts
    rows, bad = read_json_lines(chunks_path)
    if bad:
        print("  " + str(bad) + " unreadable line(s) in " + shown_path(chunks_path))
    for row in rows:
        chunk_id = str(row.get("chunk_id") or "")
        if chunk_id:
            texts[chunk_id] = str(row.get("text") or "")
    return texts


def record_chunk_ids(records: List[Dict[str, Any]]) -> List[str]:
    """The chunk id of each record, in file order, without repeats."""
    found: List[str] = []
    for record in records:
        chunk_id = str((record.get("metadata") or {}).get("chunk_id") or "")
        if chunk_id and chunk_id not in found:
            found.append(chunk_id)
    return found


def vector_key(text: str, model: str) -> str:
    """The key a stored vector is filed under: this text under this model.

    The model is in the key because two embedding models produce vectors that cannot be
    compared, so a vector made by one must never be served as if the other made it.
    """
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def load_vectors(path: Path = None) -> Dict[str, Any]:
    """The saved vectors, or an empty store when the file is not there yet.

    The file is keyed by chunk id, because a chunk id is what a person reads and what the
    answer step needs to fetch the text. Each entry remembers the hash of the text it was
    made from, so a chunk whose text changed is embedded again rather than reused.
    """
    vectors_path = Path(path) if path is not None else VECTORS_PATH
    if not vectors_path.exists():
        return {"model": "", "vectors": {}}
    try:
        loaded = json.loads(vectors_path.read_text(encoding="utf-8"))
    except ValueError:
        raise SystemExit(shown_path(vectors_path) + " is not valid JSON. Move it aside and "
                         "run step 09 again; nothing was embedded from it.") from None
    if not isinstance(loaded, dict) or not isinstance(loaded.get("vectors"), dict):
        raise SystemExit(shown_path(vectors_path) + " does not hold a vectors object. "
                         "Move it aside and run step 09 again.")
    vectors: Dict[str, Any] = {}
    for chunk_id, entry in loaded["vectors"].items():
        if not isinstance(entry, dict) or not isinstance(entry.get("values"), list):
            raise SystemExit(shown_path(vectors_path) + " has an entry for " + str(chunk_id)
                             + " without values. Move the file aside and run step 09 again.")
        vectors[str(chunk_id)] = {"key": str(entry.get("key") or ""),
                                  "values": [float(value) for value in entry["values"]]}
    return {"model": str(loaded.get("model") or ""), "vectors": vectors}


def stored_vector(store: Dict[str, Any], chunk_id: str, text: str,
                  model: str) -> Optional[List[float]]:
    """The vector already saved for this chunk and this text, or None when there is none."""
    entry = store["vectors"].get(chunk_id)
    if not entry:
        return None
    if entry.get("key") != vector_key(text, model):
        return None
    return entry.get("values")


def put_vector(store: Dict[str, Any], chunk_id: str, text: str, model: str,
               values: List[float]) -> None:
    """Save one chunk's vector under its chunk id, with the hash of the text it came from."""
    store["vectors"][chunk_id] = {"key": vector_key(text, model), "values": values}


def save_vectors(store: Dict[str, Any], path: Path = None) -> None:
    """Write the vectors file, creating its folder, so a crash never loses finished work."""
    vectors_path = Path(path) if path is not None else VECTORS_PATH
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    document = {"model": str(store.get("model") or ""), "vectors": store["vectors"]}
    vectors_path.write_text(json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8")


def post_json(url: str, key: str, body: Dict[str, Any]) -> Dict[str, Any]:
    """One POST with the key in a header, and a plain message when the API refuses."""
    from urllib.request import Request, urlopen

    request = Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                      headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:400]
        raise ValueError("the embedding call failed (http " + str(error.code) + "): "
                         + detail) from None
    except urllib.error.URLError as error:
        raise ValueError("the embedding call could not reach the API: "
                         + str(error.reason)) from None


def embed_text(text: str, task: str, settings: Dict[str, Any], key: str) -> List[float]:
    """One embedding for one text, with the task type the model was trained to use.

    A model that rejects the taskType field is retried once without it, and the caller is
    told, rather than the whole run dying on one unverified field name.
    """
    model = str(settings["embedding_model"])
    url = EMBED_URL + model + ":embedContent"
    body: Dict[str, Any] = {"model": "models/" + model,
                            "content": {"parts": [{"text": text}]},
                            "taskType": task}
    attempts = max(1, int(settings["attempts"]))
    wait = float(settings["retry_seconds"])
    for attempt in range(1, attempts + 1):
        try:
            answer = post_json(url, key, body)
            values = ((answer.get("embedding") or {}).get("values")) or []
            if not values:
                raise ValueError("the embedding call returned no values")
            return [float(value) for value in values]
        except ValueError as error:
            message = str(error)
            if "taskType" in message and "taskType" in body:
                body.pop("taskType")
                print("  the API rejected taskType, so it is dropped for this run")
                continue
            if "http 429" not in message and "http 5" not in message:
                raise
            if attempt == attempts:
                raise
            print("  " + message.split(":")[0] + "; waiting " + str(wait) + " s and retrying")
            time.sleep(wait)
    raise SystemExit("The embedding call did not succeed after " + str(attempts) + " attempts.")


def cosine(left: List[float], right: List[float]) -> float:
    """Cosine similarity, zero when either vector has no length."""
    if len(left) != len(right):
        raise SystemExit("Two vectors have different lengths (" + str(len(left)) + " and "
                         + str(len(right)) + "), so they were made by different models. "
                         "Run step 09 again with one model.")
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for position in range(len(left)):
        dot = dot + left[position] * right[position]
        left_norm = left_norm + left[position] * left[position]
        right_norm = right_norm + right[position] * right[position]
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (math.sqrt(left_norm) * math.sqrt(right_norm))


def search(question_vector: List[float], store: Dict[str, Any],
           top_k: int) -> List[Tuple[float, str]]:
    """The nearest stored vectors, best first, as (score, chunk id) pairs."""
    scored: List[Tuple[float, str]] = []
    for chunk_id in store["vectors"]:
        scored.append((cosine(question_vector, store["vectors"][chunk_id]["values"]),
                       str(chunk_id)))
    scored.sort()
    scored.reverse()
    return scored[:max(1, top_k)]


def retrieve(question: str, store: Dict[str, Any], settings: Dict[str, Any],
             key: str) -> List[Tuple[float, str]]:
    """Embed the question as a query and return the nearest chunks."""
    query_vector = embed_text(question, str(settings["query_task"]), settings, key)
    return search(query_vector, store, int(settings["top_k"]))


def answer_model(settings: Dict[str, Any]) -> Tuple[Any, str]:
    """The free-tier answer client, with the temperature pinned in the request."""
    try:
        plan = load_backend_config(BACKEND_CONFIG_PATH)
    except BackendConfigError as error:
        raise SystemExit("Cannot use configs/backend.yaml: " + str(error)) from None
    if not plan.live_authorized:
        raise SystemExit("configs/backend.yaml has live_authorized: false, so no model is "
                         "called. Set it to true on run day.")
    spec = None
    for provider in plan.providers:
        if provider.provider == "gemini":
            spec = provider
            break
    if spec is None and plan.providers:
        spec = plan.providers[0]
    if spec is None:
        raise SystemExit("configs/backend.yaml names no provider.")
    client = Client(spec.provider, spec.model, int(settings["max_output_tokens"]),
                    temperature=float(settings["temperature"]))
    try:
        client.ready()
    except ValueError as error:
        raise SystemExit(str(error)) from None
    # The answer is one JSON object with two keys, so no schema is needed and none is sent.
    client.use_json_object()
    return client, spec.provider + "/" + spec.model


def ask(client: Any, system: str, user: str) -> str:
    """One answer call, with the provider's failure surfaced as a plain message."""
    try:
        result = client.call(system, user, {})
    except CallFailure as error:
        raise SystemExit("the answer call failed: " + str(error)) from None
    return str(result.get("raw_text") or "")
