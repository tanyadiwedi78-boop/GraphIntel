"""GraphIntel live demo: ask a question, get quoted filing passages with citations.

Run locally:  streamlit run app_public/streamlit_app.py
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import streamlit as st

import answerer
import config
import corpus_store
import retriever


def show_page_setup() -> None:
    """Title, tab name and layout."""
    st.set_page_config(page_title="GraphIntel - SEC filings Q&A", page_icon="📄",
                       layout="centered")


def show_header(summary: Dict[str, Any]) -> None:
    """What the page is, and how much is behind it."""
    st.title("GraphIntel")
    st.write("Ask a question about real SEC 10-K filings. Every answer is quoted from a "
             "filing, and every quote carries the chunk it came from.")
    first = st.columns(3)
    first[0].metric("Filings", summary["filings"])
    first[1].metric("Chunks", summary["chunks"])
    first[2].metric("Companies", summary["companies"])
    st.caption("Index built " + summary["built_at"][:10] + " with "
               + summary["embedding_model"] + ".")


def show_sidebar(summary: Dict[str, Any]) -> None:
    """How it works, what it cannot do, and what is in the corpus."""
    with st.sidebar:
        st.subheader("How a question is answered")
        st.write("1. The question is embedded with the same small model that embedded the chunks.")
        st.write("2. The fifty nearest chunks by cosine are scored again on the question's own words.")
        st.write("3. The best five are shown as evidence, and the passages that cover the question are quoted.")
        st.write("4. Below a fixed score the app refuses instead of quoting something unrelated.")

        st.subheader("What this is not")
        st.write("No model writes the answer, so this is retrieval and citation, not generation. "
                 "The graph path from the extraction stages is not in this demo: it needs a "
                 "Neo4j or a built edge file, and neither is committed.")

        st.subheader("In the corpus")
        for filing in corpus_store.filings():
            st.write(filing["company"] + " " + filing["form"] + " filed " + filing["filed"]
                     + " (" + str(filing["chunks"]) + " chunks)")

        st.caption("Source: SEC EDGAR. Built from public filings only.")


def run_question(question: str) -> Dict[str, Any]:
    """Retrieve, quote, and time each part."""
    started = time.perf_counter()
    matches = retriever.search(question)
    search_ms = (time.perf_counter() - started) * 1000.0
    answer = answerer.build_answer(question, matches)
    total_ms = (time.perf_counter() - started) * 1000.0
    return {"matches": matches, "answer": answer, "search_ms": search_ms,
            "total_ms": total_ms}


def show_answer(result: Dict[str, Any]) -> None:
    """The quoted answer, or the refusal."""
    answer = result["answer"]
    if answer["refused"]:
        st.warning(answer["answer"])
        st.caption("Reason: " + answer.get("reason", ""))
        return
    st.markdown("#### Answer")
    st.info(answer["answer"])
    st.caption("Quoted from the filings above, not written by a model. "
               "The number in brackets is the evidence row below.")


def show_evidence(matches: List[Dict[str, Any]], result: Dict[str, Any]) -> None:
    """The retrieved chunks, best first, with the metadata a reader needs to check them."""
    quoted = set()
    for quote in result["answer"]["quotes"]:
        quoted.add(quote["citation"])
    st.markdown("#### Evidence")
    for match in matches:
        chunk = match["chunk"]
        marker = ""
        if match["rank"] in quoted:
            marker = " · quoted"
        title = ("[" + str(match["rank"]) + "] " + match["label"] + " · score "
                 + str(round(match["score"], 2)) + marker)
        kind = "table"
        if not chunk["is_table"]:
            kind = "text"
        with st.expander(title):
            st.write(chunk["text"])
            st.caption("chunk " + chunk["chunk_id"] + " · accession " + chunk["accession"]
                       + " · about " + str(chunk["est_tokens"]) + " tokens · " + kind)


def show_timing(result: Dict[str, Any]) -> None:
    """How long the answer took, so a reader can judge the demo honestly."""
    st.caption("Search " + str(round(result["search_ms"])) + " ms · total "
               + str(round(result["total_ms"])) + " ms on the machine serving this page.")


def main() -> None:
    show_page_setup()
    summary = corpus_store.corpus_summary()
    show_header(summary)
    show_sidebar(summary)

    question = st.text_area("Your question", height=80,
                            placeholder="Which reportable segments does Apple report?")
    pressed = st.button("Ask", type="primary")
    picked = ""
    columns = st.columns(len(config.EXAMPLE_QUESTIONS))
    for position in range(len(config.EXAMPLE_QUESTIONS)):
        example = config.EXAMPLE_QUESTIONS[position]
        if columns[position].button("Example " + str(position + 1)):
            picked = example
    if picked:
        question = picked
        pressed = True

    if not pressed:
        st.caption("Examples: " + " | ".join(config.EXAMPLE_QUESTIONS))
        return
    if not question.strip():
        st.warning("Type a question first.")
        return

    with st.spinner("Searching the filings"):
        result = run_question(question.strip())
    show_answer(result)
    show_evidence(result["matches"], result)
    show_timing(result)


if __name__ == "__main__":
    main()
