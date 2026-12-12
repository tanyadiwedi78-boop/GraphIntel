"""The closed type sets, and the one rule that may map a near miss onto them.

The schema already refuses an invented type: entity_type and relationship_type
are Literal enums built from configs/ontology.json, so a model answer carrying
"Firm" fails validation instead of becoming a node. This module is the second
line: it maps the near misses a model actually writes onto the canonical label,
records every mapping it made, and refuses anything with no canonical match.

Nothing enters the graph that one of these rules did not put there.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# Near misses seen in extraction answers, keyed by the lowercased label a model
# wrote. A label whose value is None has no canonical type and is refused.
ENTITY_ALIASES = {
    "company": "Company", "corporation": "Company", "corp": "Company",
    "firm": "Company", "business": "Company", "enterprise": "Company",
    "organization": "Company", "organisation": "Company", "org": "Company",
    "public company": "Company", "registrant": "Company",
    "subsidiary": "Subsidiary", "sub": "Subsidiary", "subsidiaries": "Subsidiary",
    "industry": "Industry", "sector": "Industry", "market": "Industry",
    "technology": "Technology", "tech": "Technology", "platform": "Technology",
    "risk": "Risk", "risk factor": "Risk", "riskfactor": "Risk", "threat": "Risk",
    "financial metric": "FinancialMetric", "financialmetric": "FinancialMetric",
    "metric": "FinancialMetric", "financial": "FinancialMetric",
    "product": "Product", "service": "Product", "offering": "Product",
    "person": None, "individual": None, "executive": None, "officer": None,
}

RELATION_ALIASES = {
    "owns": "OWNS", "own": "OWNS", "subsidiary of": "OWNS",
    "operates in": "OPERATES_IN", "operates_in": "OPERATES_IN",
    "competes with": "COMPETES_WITH", "competes_with": "COMPETES_WITH",
    "competitor of": "COMPETES_WITH", "competes": "COMPETES_WITH",
    "depends on": "DEPENDS_ON", "depends_on": "DEPENDS_ON",
    "develops": "DEVELOPS", "develop": "DEVELOPS",
    "faces": "FACES", "exposed to": "FACES", "is exposed to": "FACES",
    "reports": "REPORTS", "reported": "REPORTS",
    "acquired": "ACQUIRED", "acquires": "ACQUIRED", "acquisition of": "ACQUIRED",
    "mentions": "MENTIONS", "offers": "MENTIONS", "provides": "MENTIONS",
}


def clean_label(label: Any) -> str:
    """A label as it is looked up: text, trimmed, single-spaced and lowercased."""
    return " ".join(str(label).split()).casefold()


def canonical_entity_types(ontology: Any) -> List[str]:
    """The seven entity types the schema allows, from the ontology the run used."""
    return list(ontology.entity_types)


def canonical_relationship_types(ontology: Any) -> List[str]:
    """The relationship types the schema allows."""
    return sorted(ontology.relations)


def normalize_entity_type(label: Any, ontology: Any) -> Tuple[Optional[str], str]:
    """The canonical entity type for this label, and how it was decided.

    Returns (type or None, decision) where decision is "canonical", "mapped" or
    "refused". A refused label never becomes a node.
    """
    allowed = canonical_entity_types(ontology)
    text = clean_label(label)
    for name in allowed:
        if text == clean_label(name):
            return name, "canonical"
    mapped = ENTITY_ALIASES.get(text)
    if mapped in allowed:
        return mapped, "mapped"
    return None, "refused"


def normalize_relationship_type(label: Any, ontology: Any) -> Tuple[Optional[str], str]:
    """The canonical relationship type for this label, and how it was decided."""
    allowed = canonical_relationship_types(ontology)
    text = clean_label(label)
    for name in allowed:
        if text == clean_label(name):
            return name, "canonical"
    mapped = RELATION_ALIASES.get(text)
    if mapped in allowed:
        return mapped, "mapped"
    return None, "refused"


def normalize_record_types(record: Dict[str, Any], ontology: Any) -> Dict[str, Any]:
    """Every entity and relationship type in one record, with the mappings it needed.

    The record is not modified: the caller decides whether to use the result.
    """
    mappings: List[Dict[str, Any]] = []
    refused: List[Dict[str, Any]] = []
    for entity in record.get("entities") or []:
        original = entity.get("entity_type")
        canonical, decision = normalize_entity_type(original, ontology)
        if decision == "mapped":
            mappings.append({"kind": "entity", "from": original, "to": canonical,
                             "name": entity.get("canonical_name")})
        if decision == "refused":
            refused.append({"kind": "entity", "from": original,
                            "name": entity.get("canonical_name")})
    for edge in record.get("relationships") or []:
        original = edge.get("relationship_type")
        canonical, decision = normalize_relationship_type(original, ontology)
        if decision == "mapped":
            mappings.append({"kind": "relationship", "from": original, "to": canonical,
                             "source": edge.get("source_entity"),
                             "target": edge.get("target_entity")})
        if decision == "refused":
            refused.append({"kind": "relationship", "from": original,
                            "source": edge.get("source_entity"),
                            "target": edge.get("target_entity")})
    return {"mappings": mappings, "refused": refused,
            "passed": not refused}
