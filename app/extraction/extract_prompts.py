"""The prompt and the JSON schema for the extraction phase: one static system prompt.

Everything that tells the model what to do lives in SYSTEM_PROMPT, which never
changes between chunks, so a provider that caches prompt prefixes can cache it.
The chunk is the only per-chunk content and it travels in the user message, with
one line naming its id.

The output shape is hers: an entities list and a relationships list. There is no
confidence field and no metadata block; the metadata block is attached from the
chunk record by step 02, because every field in it is known before the call.

Run:  nothing calls this file directly; 02_extract.py imports it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

VOCABULARY_PATH = Path(__file__).resolve().parent / "vocabulary.json"

# Bumped whenever the prompt text changes. It is part of the cache key, so an
# answer produced by an older prompt can never be read back as if it were current.
PROMPT_VERSION = "span-gate-v20"

MAX_ENTITIES = 12
MAX_RELATIONSHIPS = 12
# Sized for the shape this asks for, not copied from a screenshot. A maximal answer, twelve
# entities with descriptions and aliases plus twelve relationships each carrying an eighty
# word evidence quote and the chunk id, measures 2,743 tokens; at fifty words it is 2,347.
# 4,000 leaves about 30% headroom over the long case rather than relying on the retry below,
# and it stays under the smallest provider cap on the request path (4,096 in
# configs/backend.yaml), so no provider clips it. The caps are 12 entities and 12 relationships.
MAX_OUTPUT_TOKENS = 4000
MAX_CHUNK_CHARS = 3500
# A chunk shorter than this is a heading or a stray line, not text that can state a
# relationship. Digits count as words, so a financial table is never dropped for
# being numeric: the old 55% letter rule did exactly that and took real tables with it.
MIN_WORDS = 20
TEMPERATURE = 0.0
MAX_ATTEMPTS = 2
MAX_BACKOFF_SECONDS = 30.0

ENTITY_FIELDS = ("canonical_name", "aliases", "type", "description")
# The relationship carries a locator, not a quote. The model names the sentence it used by
# its first few words, and step 02 copies that sentence out of the chunk, so the stored
# evidence is a slice of the chunk and cannot differ from it in a single character.
RELATIONSHIP_FIELDS = ("source", "target", "type", "evidence_start", "fiscal_year",
                       "source_chunk_id")
EVIDENCE_START_DESCRIPTION = ("The first five to ten words of the sentence from the chunk "
                              "that states this relationship, copied exactly as the chunk "
                              "writes them. Do not paraphrase and do not write the whole "
                              "sentence: the code copies the full sentence out of the chunk "
                              "itself.")


def load_vocabulary(path: Path = None) -> Dict[str, Any]:
    """The closed type lists, read from the one file that holds them."""
    source = Path(path or VOCABULARY_PATH)
    if not source.exists():
        raise SystemExit("The type vocabulary is missing: " + str(source))
    return json.loads(source.read_text(encoding="utf-8"))


def entity_types(vocabulary: Dict[str, Any]) -> List[str]:
    """Entity type names in the order the vocabulary file lists them."""
    return list(vocabulary["entity_types"].keys())


def relationship_types(vocabulary: Dict[str, Any]) -> List[str]:
    """Relationship type names in the order the vocabulary file lists them."""
    return list(vocabulary["relationship_types"].keys())


# MENTIONS stays in the vocabulary file, so a record that carries one is still valid, but it
# is not offered to the model: "no other type fits" is a licence to label every sentence that
# names two things, and v16 used it that way. The prompt asks for a specific type or no edge;
# a stray MENTIONS that arrives anyway is accepted rather than failing the whole record.
PROMPT_HIDDEN_RELATIONSHIPS = ("MENTIONS",)


def type_lines(vocabulary: Dict[str, Any]) -> str:
    """The closed lists as one line each, so the model sees every name it may use."""
    entity_lines = []
    for name, meaning in vocabulary["entity_types"].items():
        entity_lines.append("- " + name + ": " + meaning)
    relationship_lines = []
    for name, meaning in vocabulary["relationship_types"].items():
        if name in PROMPT_HIDDEN_RELATIONSHIPS:
            continue
        relationship_lines.append("- " + name + ": " + meaning)
    return ("Entity types:\n" + "\n".join(entity_lines)
            + "\n\nRelationship types:\n" + "\n".join(relationship_lines))


def system_prompt(vocabulary: Dict[str, Any]) -> str:
    """The whole instruction set, identical for every chunk and every provider."""
    return """You extract a knowledge graph from one chunk of an SEC filing.

Return one JSON object with exactly two keys: "entities" and "relationships".

Every entity is an object with exactly these fields:
- canonical_name: the verbatim span from the chunk, exactly as the filing writes it, without the filing's line breaks. Every name you return must be an exact, case-sensitive substring of the chunk.
- aliases: a list of other names the chunk uses for the same thing; [] when there are none.
- type: one name from the entity type list below, spelled exactly as listed.
- description: one short sentence, from this chunk only.

Every relationship is an object with exactly these fields:
- source: the canonical_name of an entity in this record, copied exactly.
- target: the canonical_name of an entity in this record, copied exactly, never the source itself.
- type: one name from the relationship type list below, spelled exactly as listed.
- evidence: the sentence from the chunk that states this relationship, copied character
  for character. Do not shorten it, correct it, or join two sentences.
- fiscal_year: the four digit year in the period line of the user message, as an integer.
- source_chunk_id: the chunk id given at the top of the user message.

You are a deterministic span-extraction engine for corporate filings.
You do NOT summarize, paraphrase, generalize, infer, or normalize text.
Every extracted entity name and every evidence string must be a verbatim substring of the chunk.

EXTRACTION PIPELINE (execute internally in order)

Stage 1 - Candidate Span Scan
- Read the chunk sentence by sentence.
- Collect every proper noun, company/org name, alphanumeric product/SKU/model token, architecture/software stack, IP/cache block, named standard/regulation, and explicitly titled risk heading.
- Split EVERY enumeration/list on commas, slashes, "and", and "or" into separate atomic spans. Never merge sibling items into one span.

Stage 2 - Span Gate (DROP a candidate if ANY rule matches)
- Not an exact, case-sensitive substring of the chunk.
- Contains a descriptive clause, verb phrase, or generic legal scope (e.g., "federal, state, local or international laws and regulations").
- Starts with "the", "a", "an", "any", "such", "various", "certain", or "other".
- Longer than 8 words (unless it is a verbatim capitalized filing section heading).
- Generic common noun with no proper name or model/version number (e.g., "products", "chips", "laws", "regulations", "customers").

Stage 3 - Typed Emission
- Emit ONLY from the entity types listed below.
- Products / SKUs / Tech: emit EVERY individual named token separately. Preserve exact casing and numeric/version suffixes (e.g., emit MI250, MI210, CDNA, ROCm, RDNA 2, and Infinity Cache as 6 separate entities).
- RISK: emit ONLY if the chunk gives a specific named risk, regime, or titled heading (1-5 words). If a sentence only describes risk or compliance generically, emit NO RISK entity.

Stage 4 - Grounded Relationships
- Emit ONLY from the relationship types listed below.
- Emit a relationship ONLY when BOTH conditions hold:
  1. source and target match an emitted entity's canonical_name verbatim.
  2. A single sentence in the chunk explicitly states the relationship.
- The evidence field names that sentence by its first few words; the code copies it out of the chunk character for character, so never write the sentence yourself.
- If no explicit relationship exists, return "relationships": [].

RULES:
1. Use at most """ + str(MAX_ENTITIES) + """ entities and at most """ + str(MAX_RELATIONSHIPS) + """ relationships.
2. Extract only what this chunk states. Do not use outside knowledge and do not infer.
3. Every relationship's source and target must be entities in the same record.
4. Every evidence string must appear character for character in the chunk.
5. No confidence field, no scores, no metadata block, no commentary outside the JSON.
6. If the chunk states no entity other than the registrant, return the registrant on its own and an empty relationships list.
7. The registrant is an entity in every record. When the chunk states the registrant's legal name, use that name; otherwise name it with the ticker on the first line of the user message. Do not list "The Company", "we", "our", "us", "the Registrant" or "the issuer" as an alias: a self-reference names whichever company filed the document, so it says nothing about which company this is, and it is never the name of anything else.
8. When two or more entities appear in the chunk, extract the relationships the chunk actually states between them. Every relationship must use a specific type from the list above. If no specific type fits what the sentence says, emit no relationship for that sentence: a missing edge is a smaller error than a wrong one. A relationship is only emitted when its evidence sentence names both endpoints and states what one does to the other. A sentence that merely mentions two entities together, lists them, or puts them in the same table produces no edge. The exception is a list that states the relation itself: when the text says that a set of named companies are its competitors, or names the suppliers, foundries or customers it depends on, emit one edge per named company, COMPETES_WITH for a competitor and DEPENDS_ON for a supplier, foundry or customer, with the sentence that introduces the list as the evidence. Never invent a relationship the text does not state. Return an empty relationships list only when the chunk states none, and never pad the list to look complete.
9. When the user message names Item 1A, the chunk is the risk factors section: name the specific risks the text states, one RISK entity per risk, each written in a few words as the filing describes it rather than as a general category, and never fold two risks into one. Do not invent a risk the text does not state: if the chunk names none, return the entities it does name and no RISK entity.
10. When the user message names Item 7, the chunk is management's discussion and analysis. Name each segment, product line, platform or geography the text reports on, name the measure it reports (revenue, operating income, margin or units), and connect the registrant to the measure with REPORTS, using the sentence or the table line that states the figure as the evidence. A table line that names the measure and the period counts as a stated relationship for this item.

""" + type_lines(vocabulary) + """

The JSON object has this shape. The chunk below is a worked example: it names three
things and states two relationships, and every source and target is copied from the
entities list above it.

Chunk: "Acme Corp designs and sells the Widget Engine. Northwind LLC accounted for 22% of
Acme Corp's revenue in fiscal 2025. Acme Corp depends on Northwind LLC for distribution in
Europe."

{"entities": [{"canonical_name": "Acme Corp", "aliases": [],
"type": "ORGANIZATION", "description": "The registrant, which designs and sells the Widget Engine."},
{"canonical_name": "Northwind LLC", "aliases": [],
"type": "ORGANIZATION", "description": "A customer that accounted for 22% of revenue and distributes the product in Europe."},
{"canonical_name": "Widget Engine", "aliases": [],
"type": "PRODUCT", "description": "The product Acme Corp designs and sells."}],
"relationships": [{"source": "Acme Corp", "target": "Widget Engine", "type": "DEVELOPS",
"evidence": "Acme Corp designs and sells the Widget Engine.", "fiscal_year": 2025,
"source_chunk_id": "the chunk id from the user message"},
{"source": "Acme Corp", "target": "Northwind LLC", "type": "DEPENDS_ON",
"evidence": "Acme Corp depends on Northwind LLC for distribution in Europe.",
"fiscal_year": 2025, "source_chunk_id": "the chunk id from the user message"}]}

CONTRASTIVE EXAMPLE
Chunk: "Our data center GPUs including AMD Instinct MI250 and MI210 built on CDNA architecture with ROCm software, as well as RDNA 2 and Infinity Cache, are subject to federal, state, local or international laws and regulations."

WRONG (do NOT output):
- "AMD Instinct GPUs" (collapsed list)
- "federal, state, local or international laws and regulations" typed as RISK (descriptive prose clause)

RIGHT:
- Emit separate entities for: "AMD", "MI250", "MI210", "CDNA", "ROCm", "RDNA 2", "Infinity Cache"
- Emit NO RISK entity (the legal clause is generic prose, not a named risk/heading)

The registrant is an entity in its own right, so list it, and a relationship may point at
any entity type, not only at another organization. Before returning, read each relationship
back: if its source or target is not the name of an entity in your entities list,
either correct it to that name or add the missing entity."""


def user_message(chunk: Dict[str, Any], text: str) -> str:
    """The chunk id, the registrant's ticker, the section and the chunk text.

    The section line is what rule 9 needs: a risk-factors chunk is asked for its named
    risks, and a chunk with no item label is told so rather than guessed at.
    """
    section = str(chunk.get("item_id") or "").strip()
    label = ("Item " + section) if section else "not labelled"
    return ("chunk_id: " + str(chunk.get("chunk_id") or "") + "\n"
            + "registrant_ticker: " + str(chunk.get("ticker") or "") + "\n"
            + "period: " + str(chunk.get("period") or "unknown") + "\n"
            + "section: " + label + "\n\n"
            + text)


def entity_schema(vocabulary: Dict[str, Any]) -> Dict[str, Any]:
    """The entity object as JSON Schema, closed to every field not listed."""
    return {"type": "object",
            "properties": {"canonical_name": {"type": "string"},
                           "aliases": {"type": "array", "items": {"type": "string"}},
                           "type": {"type": "string", "enum": entity_types(vocabulary)},
                           "description": {"type": "string"}},
            "required": list(ENTITY_FIELDS), "additionalProperties": False}


def relationship_schema(vocabulary: Dict[str, Any]) -> Dict[str, Any]:
    """The relationship object as JSON Schema, closed to every field not listed."""
    return {"type": "object",
            "properties": {"source": {"type": "string"}, "target": {"type": "string"},
                           "type": {"type": "string", "enum": relationship_types(vocabulary)},
                           "evidence_start": {"type": "string",
                                              "description": EVIDENCE_START_DESCRIPTION},
                           "fiscal_year": {"type": "integer"},
                           "source_chunk_id": {"type": "string"}},
            "required": list(RELATIONSHIP_FIELDS), "additionalProperties": False}


# The keys Gemini's responseSchema message has no field for, so they are dropped from the
# request at every depth. additionalProperties is the one that is refused outright: a run on
# 26 Dec came back 400 "Unknown name additionalProperties at
# generation_config.response_schema.properties[0].value.items: Cannot find field", which is
# the entity object's own additionalProperties, not the top-level one. The rest are
# maxItems is left out for the same reason the code always left it out here, and because the
# validator enforces both caps (extract_answers.py: more than 8 entities, more than 12
# relationships), so a bounded request buys nothing the answer check does not already do.
# The rest are JSON-Schema-only structural keywords the message cannot represent either, and
# none of them is emitted by the schema below today.
#
# Dropping them weakens nothing we enforce: the reply is still judged against the full
# schema and the closed vocabulary by extract_answers.judge_answer, which is where the
# contract has always been enforced. The request is only what the model is asked to honour.
GEMINI_UNSUPPORTED_KEYS = ("additionalProperties", "maxItems", "minItems", "$defs",
                           "definitions", "$schema", "$id", "$ref", "patternProperties",
                           "unevaluatedProperties", "dependencies", "dependentSchemas",
                           "dependentRequired", "const", "if", "then", "else", "examples")


def gemini_response_schema(schema: Any) -> Any:
    """The same schema with the keys Gemini's responseSchema cannot take, removed everywhere."""
    if isinstance(schema, dict):
        return {key: gemini_response_schema(value) for key, value in schema.items()
                if key not in GEMINI_UNSUPPORTED_KEYS}
    if isinstance(schema, list):
        return [gemini_response_schema(item) for item in schema]
    return schema


def strict_schema(vocabulary: Dict[str, Any], for_gemini: bool = False) -> Dict[str, Any]:
    """The whole answer as JSON Schema for providers that enforce one.

    Gemini's responseSchema subset rejects additionalProperties, at any depth, and the
    code leaves maxItems out there too; the validator enforces the caps instead.
    """
    entities: Dict[str, Any] = {"type": "array", "items": entity_schema(vocabulary)}
    relationships: Dict[str, Any] = {"type": "array",
                                     "items": relationship_schema(vocabulary)}
    if not for_gemini:
        entities["maxItems"] = MAX_ENTITIES
        relationships["maxItems"] = MAX_RELATIONSHIPS
    schema: Dict[str, Any] = {"type": "object",
                              "properties": {"entities": entities,
                                             "relationships": relationships},
                              "required": ["entities", "relationships"]}
    if not for_gemini:
        schema["additionalProperties"] = False
        return schema
    return gemini_response_schema(schema)


def json_object_hint() -> str:
    """The one line that asks for a bare JSON object when no schema can be sent."""
    return "Return one JSON object and nothing else, with no code fences and no commentary."
