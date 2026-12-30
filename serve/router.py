"""Which path a question takes: the graph, the passages, or both.

architecture.md asks for a cheap router with an enum and a fallback that runs both
paths. This is that router, with no model call: a question that names two companies,
or that asks how two things are related, is a graph question; a question that asks
what one filing says is a passage question; anything in between runs both.

The rules are here rather than in a prompt so a routing decision can be read, tested
and argued with. Every answer carries the decision and the reason it was made.

Why the rules and not a small model: a router that costs a call has to be right more
often than these words to earn its place, and the routing is logged either way, so
the data to replace this with a measured model is collected from day one.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# A word or phrase that only makes sense as a question about a link between things.
RELATION_WORDS = (
    "competitor", "compete", "customer", "supplier", "partner", "subsidiar",
    "acquire", "acquisition", "depend", "rely", "relate", "relationship",
    "connected", "connection", "between", "both", "compare", "shared", "also names",
    "name as", "names as", "linked", "link between", "common", "overlap",
)

# A word or phrase that asks what a passage says, including every numeric lookup: a
# figure is read out of the filing's sentence, so that is a passage question too.
LOOKUP_WORDS = (
    "what is", "what are", "what was", "what were", "what does", "what do",
    "say about", "says about", "according to", "mention", "mentions", "disclose",
    "define", "definition", "how much", "how many", "when did", "describe",
    "explain", "summarise", "summarize", "policy", "revenue", "margin",
    "risk factor", "headcount", "employees", "spend", "cost", "growth", "percent",
    "guidance",
)

WORD_PATTERN = re.compile(r"[^a-z0-9]+")

VECTOR = "vector"
GRAPH = "graph"
BOTH = "both"


def normalise(text: str) -> str:
    """Lower case words separated by single spaces, so a name matches however it is typed."""
    return " ".join(WORD_PATTERN.sub(" ", str(text or "").casefold()).split())


def entity_names(node: Dict[str, Any]) -> List[str]:
    """Every name a node answers to: its name and its aliases."""
    return [str(node.get("name") or "")] + [str(alias) for alias in node.get("aliases") or []]


def named_entities(question: str, nodes: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """The graph nodes the question names, as ids and names, longest name first.

    A name matches as whole words only, so "Intel" does not match "intelligence". When
    one node's name sits inside another's ("Apple" and "Apple Inc"), the longer name
    wins and the shorter one is not counted twice.
    """
    lowered = " " + normalise(question) + " "
    found: List[Dict[str, str]] = []
    taken: List[str] = []
    for node in nodes:
        for name in entity_names(node):
            normalised = normalise(name)
            if not normalised or len(normalised) < 2:
                continue
            if " " + normalised + " " not in lowered:
                continue
            if any(normalised in other for other in taken):
                continue
            taken.append(normalised)
            found.append({"id": str(node.get("id") or ""), "name": str(node.get("name") or "")})
            break
    return found


def matched_words(question: str, words: Tuple[str, ...]) -> List[str]:
    """Which of these words or phrases the question uses, in the order they are listed."""
    lowered = normalise(question)
    return [word for word in words if word in lowered]


def scope_of(question: str, companies: List[str]) -> str:
    """The one corpus company the question names, or nothing.

    This is separate from the graph entities on purpose. A question can name a company
    that the graph has no node for, and its filings are still the right place to look:
    the answer is the company's own sentence, not a link between nodes.
    """
    lowered = " " + normalise(question) + " "
    found = [str(company) for company in companies
             if normalise(company) and " " + normalise(company) + " " in lowered]
    return found[0] if len(found) == 1 else ""


def route(question: str, nodes: List[Dict[str, Any]],
          companies: List[str] = None) -> Dict[str, Any]:
    """The path for this question, the entities it named, and the reason for the choice."""
    entities = named_entities(question, nodes)
    relations = matched_words(question, RELATION_WORDS)
    lookups = matched_words(question, LOOKUP_WORDS)
    scope = scope_of(question, list(companies or []))

    if not nodes:
        reason = "this bundle carries no graph, so the passages answer it"
        if scope:
            reason = reason + ", and the question names " + scope + ", so only " \
                              + scope + "'s filings are searched"
        return {"path": VECTOR, "entities": [], "relations": relations, "lookups": lookups,
                "scope": scope, "reason": reason}

    if not entities:
        reason = "the question names no company or entity the graph holds"
        if relations:
            reason = reason + ", so there is nowhere to start a walk from"
        return {"path": VECTOR, "entities": [], "relations": relations, "lookups": lookups,
                "scope": scope, "reason": reason + "; the passages answer it"}

    names = ", ".join(entity["name"] for entity in entities)
    if len(entities) >= 2:
        return {"path": GRAPH, "entities": entities, "relations": relations, "lookups": lookups,
                "scope": scope,
                "reason": "two entities are named (" + names
                          + "), so the answer is the link between them"}
    if relations:
        return {"path": GRAPH, "entities": entities, "relations": relations, "lookups": lookups,
                "scope": scope,
                "reason": "one entity is named (" + names + ") and the question asks how it "
                          "relates: " + ", ".join(relations[:3])}
    if lookups:
        return {"path": VECTOR, "entities": entities, "relations": relations, "lookups": lookups,
                "scope": scope,
                "reason": "one entity is named (" + names + ") and the question asks what a "
                          "filing says, so the passage carries the words and the figures"}
    return {"path": BOTH, "entities": entities, "relations": relations, "lookups": lookups,
            "scope": scope,
            "reason": "one entity is named (" + names + ") with no clear signal either way, "
                      "so both paths run and the citations show which one answered"}
