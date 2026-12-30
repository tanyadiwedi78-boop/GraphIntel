# GraphIntel

Extracts a knowledge graph from SEC filings, answers multi-hop questions over it, and scores those answers against a plain chunk-retrieval baseline on the same questions.

Built by Tanya Diwedi.

**Live app:** [streamlit link, add on deploy]
**Measured results:** [add the accuracy table link here, or the numbers with the sample size]

The dated build log for this project is in [BUILD-LOG.md](BUILD-LOG.md).

## The problem

A question like "which company supplies the firm that NVIDIA invested in" cannot be answered by retrieving one chunk of text. The two facts sit in different filings, and neither sentence names the other. A graph makes that link explicit, and the baseline is there so the graph has to earn its place against plain similarity search.

## How it works

Thirteen numbered stages in `app/extraction/`, each runnable on its own.

| Stage | File | What it does |
| --- | --- | --- |
| 01 | `01_select_chunks.py` | Selects the chunks every provider is given: form, ticker and year filters, then a cap |
| 02 | `02_extract.py` | Sends one chunk per request and records entities and typed relationships |
| 03 | `03_report.py` | Writes `report.md` and `report.json` for the run: latency p50 and p95, counts, failures |
| 04 | `04_resolve.py` | Collapses one-entity-per-chunk into real entities: normalise, block, compare by embedding, keep every original string as an alias |
| 05 | `05_write_graph.py` | Writes the resolved graph to Neo4j, mapping every edge endpoint through its cluster |
| 06 | `06_agent.py` | The agent loop for one question: a router, a graph path, a vector path, a merge, a citation check per claim, and a step budget |
| 07 | `07_api.py` | The same loop behind an API, plus one page to ask it |
| 08 | `08_budget.py` | Cost per document before the corpus run, read from the run state and the request trace |
| 09 | `09_embed_chunks.py` | One embedding per extracted chunk, cached by a hash of the text and the model |
| 10 | `10_retrieve_chunks.py` | The baseline: the nearest chunks by plain cosine similarity over one local index file |
| 11 | `11_answer_question.py` | Answers from the five nearest chunks, or refuses. Every cited chunk id must be one that was actually retrieved |
| 12 | `12_ask_set.py` | Asks every ready question through both answer paths and saves each answer |
| 13 | `13_score.py` | Scores the answers against the expected answers by rules. No model is called, so the number only moves when the system does |

The rest of the folder holds what the stages share: the relationship vocabulary, the prompt versions, the pre-flight rules and validator, the retry and pacing logic, and the run ledger.

## What is checked, not assumed

Every extracted relationship has to name both of its endpoints inside the sentence it cites, and that sentence has to be present in the chunk. Catch-all relationship types are dropped at validation and counted, so they can never become graph edges. Stage 11 refuses an answer that cites a chunk it was not given. The run report prints all of those counts.

## Running it

```
python app/extraction/01_select_chunks.py
python app/extraction/02_extract.py
python app/extraction/03_report.py
```

The extraction run is resumable: a chunk that already has a record is never sent again, so a run that stops picks up where it stopped.

Accuracy on one run, with no labels file yet:

```
python app/extraction/accuracy.py --run data/runs/<run-folder>
```

That prints coverage only: records with no entities, records with no edges, entities and edges per record, and how many evidence quotes are actually inside the chunk. Precision, recall and F1 need a labels file, because they compare what the model found against what should have been found. `--make-labels` writes the sheet; you mark each row correct or wrong, and add the entities and edges the model missed.

Recall counts only what was labelled. If no missed items are added to the sheet, recall is not measured, not perfect.

## Status

Extraction, resolution, graph writing, both answer paths and scoring run end to end. The public app serves a small fixed corpus. The evaluation number is measured on a small labelled sample, and the sample size is printed next to it.
