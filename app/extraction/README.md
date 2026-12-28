# Extraction and answer pipeline

SEC filings in, answers out, in stages.

Every stage is one numbered file in `app/extraction/`. They run in order. Each one reads what the one before it wrote.

Nothing under `app/extraction/` imports the `pipeline` package. This pipeline runs on a checkout where that directory is not there at all.

## Run order

| stage | file | what it does | command |
| --- | --- | --- | --- |
| 01 | `01_select_chunks.py` | picks the chunks to extract from the filings already on disk | `python app/extraction/01_select_chunks.py --tickers MSFT,NVDA --years 2026` |
| 02 | `02_extract.py` | sends each chunk to the model, writes one record per chunk | `python app/extraction/02_extract.py --concurrency 4` |
| 03 | `03_report.py` | the run's numbers in one page: yield, validity, latency, tokens | `python app/extraction/03_report.py` |
| 04 | `04_resolve.py` | merges the per-chunk entities into one entity per real company | `python app/extraction/04_resolve.py` |
| 05 | `05_write_graph.py` | maps every edge onto the merged entities, then writes the graph | `python app/extraction/05_write_graph.py --write` |
| 06 | `06_agent.py` | answers one question with a tool loop over the graph and the chunks | `python app/extraction/06_agent.py --question "Which companies does Apple depend on?"` |
| 07 | `07_api.py` | the same loop as an HTTP API, with one page to ask it | `python -m app.extraction.07_api` |
| 08 | `08_budget.py` | what the run cost, and what a bigger one would cost | `python app/extraction/08_budget.py` |
| 09 | `09_embed_chunks.py` | one Gemini embedding per extracted chunk, saved to a file | `python app/extraction/09_embed_chunks.py` |
| 10 | `10_retrieve_chunks.py` | the five chunks nearest a question, by cosine | `python app/extraction/10_retrieve_chunks.py --question "..."` |
| 11 | `11_answer_question.py` | answers from those five chunks, or refuses if a cited id was not retrieved | `python app/extraction/11_answer_question.py --question "..."` |
| 12 | `12_ask_set.py` | asks every ready question through both answer paths | `python app/extraction/12_ask_set.py` |
| 13 | `13_score.py` | scores those answers against the expected answers, no model call | `python app/extraction/13_score.py` |

Run 01 to 05 once per corpus. Run 06 or 07 per question. Run 08 and 03 to read a run. Run 09 to 13 to compare the two answer paths. 09 must run before 06 or 12, because both answer paths search only the chunks that have an embedding.

A set of twenty questions is more calls than a free tier gives in one pass: each question costs up to four graph calls plus one embedding and one answer call on the vector side. Ask it in small passes instead. `--batch 5` asks five questions and keeps the answers already in the file, so the next pass carries on where the last one stopped; `--resume` asks everything still missing; `--limit N` asks only the first N questions of the set.

Before 12, run `python app/extraction/check_questions.py`. It reads the question set and the chunks, and flags any row whose expected evidence phrase is in no chunk. Read only, no model call.

What happens when a provider pushes back, pacing, retries, the breaker, the cache and the
backpressure numbers a run prints, is written up as design in
[FAILURE-HANDLING.md](FAILURE-HANDLING.md).

02 needs a free-tier key in `.env` and `live_authorized: true` in `configs/backend.yaml`. 06 and 07 need both as well. 09 and 11 need the Gemini key. 04 needs `sentence-transformers`, which downloads `all-MiniLM-L6-v2` once, about 90 MB. 05 needs `neo4j` only when `--write` is given.

## One clean run in its own folder

A run that has to stand on its own, with nothing reused from an earlier one, gets its own
folder:

    python app/extraction/02_extract.py --out-dir data/runs/2026-12-26-night --sample 20 --no-cache
    python app/extraction/03_report.py --out-dir data/runs/2026-12-26-night
    python app/extraction/08_budget.py --out-dir data/runs/2026-12-26-night --chunks 1000

- `--out-dir` moves every file the run writes into that folder: `chunks.jsonl`,
  `records.jsonl`, `trace.jsonl`, `run_state.json`, the cache, and the report. Nothing
  outside it is read or appended to, so the shared `data/extraction_phase/records.jsonl`
  is left exactly as it was.
- `--sample N` picks N chunks spread over filing type, section and company, keeping out
  the boilerplate chunks and any chunk long enough to split into two calls, so N chunks
  are N calls and N records. The pick is deterministic and is printed before the first
  call. The chunks it picked, with the text that was sent, are written to the run
  folder, which is what makes a review sheet of exactly that run possible.
- `--no-cache` ignores stored answers and writes none. In a run folder there is nothing
  to ignore, so the run is clean even if the flag is forgotten.
- Every record now carries `run_id` and `prompt_version` in its metadata, so a line in a
  results file can be traced to the run and the prompt that produced it.
- `04_resolve.py` and `05_write_graph.py` take `--records` and `--entities`, so they can
  read a run folder too.

The sheet and the scorer for a run:

    python evals/review_sheet.py --chunks data/runs/2026-12-26-night/chunks.jsonl \
        --records data/runs/2026-12-26-night/records.jsonl \
        --out evals/night/review-items.csv --text-out evals/night/review-chunks.txt --count 20
    python evals/score_review.py --sheet evals/night/review-items.csv

The sheet carries each relationship's quote in an `evidence` column with an
`evidence_verdict` beside it, and the scorer prints evidence-quote accuracy from those
answers. A blank cell is never counted as correct: it is counted as not reviewed.

The same thing from one run folder, with intervals, and without writing the sheet by hand:

    python app/extraction/accuracy.py --run data/runs/2026-12-26-night --make-labels
    python app/extraction/accuracy.py --run data/runs/2026-12-26-night

`accuracy.py` writes `labels.csv` inside the run folder in the review sheet's own format,
one row per extracted entity and relationship plus the rows for anything missed, and one
extra `type_verdict` column for whether the type on that row is right. It scores that file
with `score_review.py`'s own arithmetic, so `evals/score_review.py` reads the same file if
you want its view. Every ratio comes with a 95 percent interval and the counts behind it.
With no labels file it prints only what needs no judgement: records with no entity, records
with no relationship, entities and edges per record, and how many quotes are really in
their chunk. It never prints a precision it cannot compute.

## What each stage reads and writes

All paths are under the repo root.

| stage | reads | writes |
| --- | --- | --- |
| 01 | `data/chunks/chunks.jsonl`, `configs/ontology.json` | `data/extraction_phase/chunks.jsonl`, `data/extraction_phase/selection_manifest.json` |
| 02 | `data/extraction_phase/chunks.jsonl`, `configs/backend.yaml`, `.env` | `data/extraction_phase/records.jsonl`, `trace.jsonl`, `run_state.json`, `cache.jsonl`, `records/` |
| 03 | `run_state.json`, `records.jsonl`, `trace.jsonl` | `reports/extraction_phase/report.md`, `report.json` |
| 04 | `records.jsonl` | `data/extraction_phase/entities.json`, `embeddings.json`, `reports/extraction_phase/resolution.json`, `resolution.md`, `resolution-pairs.jsonl` |
| 05 | `records.jsonl`, `entities.json` | `data/extraction_phase/graph_plan.json`, `graph_nodes.json`, `graph_edges.json`; Neo4j with `--write` |
| 06 | `chunks.jsonl`, `entities.json`, `graph_edges.json`, `chunk_vectors.json`, `configs/backend.yaml` | `data/extraction_phase/agent_runs.jsonl`, `agent_conversation.json`, `agent_memory.json` |
| 07 | the same as 06 | the same as 06, plus the HTTP responses |
| 08 | `trace.jsonl`, `chunks.jsonl`, `run_state.json` | nothing, it prints |
| 09 | `records.jsonl`, `chunks.jsonl`, `configs/qa.yaml`, `.env` | `data/extraction_phase/chunk_embeddings.json` |
| 10 | `chunk_embeddings.json`, `configs/qa.yaml` | nothing, it prints |
| 11 | `chunk_embeddings.json`, `chunks.jsonl`, `configs/qa.yaml` | nothing, it prints |
| 12 | `app/extraction/questions.json`, the graph path (06), the vector path (11) | `data/extraction_phase/answers.jsonl` |
| 13 | `questions.json`, `answers.jsonl` | `data/extraction_phase/scores.json` |

Both answer paths search the same chunks: the ones that have an embedding in `data/extraction_phase/chunk_embeddings.json`, which 09 writes. Nothing searches a chunk the other path cannot see.

The models differ, the corpus does not:

- 06's vector tool reads `chunk_vectors.json`, made locally with `all-MiniLM-L6-v2`, for those chunks only.
- 09, 10 and 11 search `chunk_embeddings.json`, made with Gemini `gemini-embedding-001`.

Stage 12 prints one line per path saying how many chunks it searched. A chunk with no embedding is reported as outside the run rather than searched, so neither column can quietly widen its own corpus. 09 has to run before 06 or 12: with no embeddings there is nothing to search, and the run says so instead of falling back to every chunk.

## One record

`records.jsonl` has one line per chunk. The shape is her schema:

    metadata        chunk_id, doc_id, company_ticker, filing_type, fiscal_year, section, page_number
    entities        canonical_id, canonical_name, aliases, type, description
    relationships   source, target, type, evidence, fiscal_year, source_chunk_id

Metadata is filled from the chunk, never by the model. There is no confidence field. The per-call facts, provider, tokens, latency, cache key, go to `trace.jsonl`, joined by chunk id.

The model does not write the `evidence` string. It sends `evidence_start`, the first few words of the sentence it used, and step 02 copies that sentence out of the chunk. So the stored quote is a slice of the chunk and cannot differ from it in a character; `evidence_start` is a locator, and it never reaches a record.

## Rules a reader must know

- No PERSON type. The vocabulary has eight types, and a person named in a filing lands in the nearest one, usually ORGANIZATION. Deliberate, with a known cost.
- A self-reference such as "The Company", "we" or "the Registrant" resolves to the registrant. It never becomes its own node.
- An entity whose name is only a heading is dropped, and the edges that used it are dropped with it.
- The registrant's id is the slug of the ticker, always. `apple_inc` becomes `aapl`. The legal name stays the display name and goes in the aliases.
- The registrant is found by the filing company's name from `configs/companies.json`, so a model writing "Apple Inc." or "AAPL" gives the same id.
- The prompt version is in the cache key: `PROMPT_VERSION` is `canonical-id-v19`. A change to how an answer is judged needs a bump, or a cached chunk replays the old defect.
- v17 asks for a specific relationship type or no edge at all, and no longer offers `MENTIONS` as the fallback: "no other type fits" was a licence to label every sentence that named two things. An answer that carries one anyway loses that edge and keeps everything else: `extract_answers.py` drops it and counts it as `catch_all_dropped`, printed as "catch-all edges dropped" by 02 and 03.
- v17 also stops asking for the first-person phrases as aliases ("The Company", "we", "our", "us", "the Registrant", "the issuer"), and the validator strips them if a model offers them anyway, so they never reach a record or a node. They still resolve to the registrant: `is_the_registrant` recognises a self-reference name, which is what that rule relies on.
- v17 also asks a risk-factors chunk (the user message now carries a `section:` line) for the specific risks it names, one `RISK` entity per risk, and never invents one. `03_report.py` counts the records that named no `RISK` entity, and the Item 1A share apart, so a risk chunk that came back with only the registrant is visible instead of silent.
- `04_resolve.py` never matches on a first-person phrase. `we`, `our`, `us`, `the company`, `the registrant` and `the issuer` are dropped from the aliases before anything is compared, a mention named that way blocks on nothing but its own ticker, and two companies' "The Company" mentions can therefore never be compared, whatever the vectors say.
- The cache stores the judged record, not the raw answer.
- v19 stops asking for the quote. The model names the sentence (`evidence_start`: its first five to ten words) and `extract_answers.py` copies the sentence out of the chunk, so the stored quote is verbatim by construction. Finding the sentence folds typography only (curly and straight quotes, registered and trademark signs, every Unicode space, the hyphen and dash variants, spaced digits, case); the copy is the chunk's own text, so the fold cannot change a word of what is stored.
- A locator that matches nowhere is a real failure and says so: the edge is dropped with the reason "the sentence was not found in the chunk". A locator that matches only its first few words still finds the sentence, because the copy is the chunk's text either way.
- One rejected relationship drops that relationship and keeps the record. The record is written with its entities and its remaining edges, and the drop is counted by reason: `relationships_dropped`, `dropped_by_reason`, `evidence_rejected` (the sentence could not be found) and `all_edges_dropped` (a record that lost every edge and was written anyway). 02 and 03 print them.
- A record with no relationships is valid. `entity_only` and `all_edges_dropped` say whether the model proposed none or the checks removed all of them.
- The extraction phase never writes to a database. 05 is the only stage that can, and only with `--write`.
- A model call is retried three times on a rate limit, a server error or a transport failure, waiting the retry-after the provider names, capped at 30 seconds. A key, a payment wall, a quota wall or a bad request is not retried.
- In the answers file, `path_unavailable` means a path never built, and `path_error` means a call failed. The reason is in the row's `error` field, and a failed row is asked again on the next pass.

## Against architecture.md

| architecture.md | state |
| --- | --- |
| Phase 1: a corpus with real relationships | built: ten companies in `configs/companies.json`, forms 10-K and 8-K |
| Phase 1: the ontology fixed before the code | built: eight entity types and nine relationship types in `app/extraction/vocabulary.json` |
| Phase 1: strict schema, validate, retry the failures | built: `extract_answers.py` validates, `extract_run.py` retries |
| Phase 1: entity resolution by embedding similarity, aliases kept | built: `04_resolve.py`, `all-MiniLM-L6-v2`, 0.85 cut, blocked candidates, every original string kept |
| Phase 1: MERGE rather than CREATE | built: `05_write_graph.py` merges on node id and on the edge key |
| Phase 1: every edge carries its chunk id | built: `source_chunk_id` on every relationship |
| Phase 1: budget per document, cache by document hash | built: `08_budget.py`, `result_cache.py` keyed on chunk text, prompt version, model and schema |
| Phase 1: a confidence field | not built: her schema has none, by her decision |
| Phase 2: embed the chunks into pgvector | not built: the vectors are one JSON file, `chunk_embeddings.json` |
| Phase 2: HNSW, `ef_search`, recall at k | not built |
| Phase 2: both stores share the chunk ids | built: the same chunk id in records, edges and vectors |
| Phase 3: a cheap router with an enum and a fallback | not built: the model picks a tool each step, and no routing decision is logged |
| Phase 3: parameterised Cypher, never model-written Cypher | built differently: the answer path reads `graph_edges.json`, so there is no Cypher at all |
| Phase 4: paths as statements, labelled context, a citation per claim | partly: 06 and 11 both check every citation against what was retrieved; graph facts and passages are not labelled apart in the prompt |
| Phase 5: fifty to a hundred questions with hop counts | partly: twenty questions and two examples, fourteen one-hop and six two-hop, two of them unanswerable on purpose; every expected answer is quoted from Apple's FY2022 10-K |
| Phase 5: both systems, accuracy by hop count | not run: 12 and 13 are built, and neither answerer has run against a live model yet |
| Phase 5: latency and cost per query | not measured |
| Phase 5: the benchmark table at the top of the README | not built |
| Done when: an API endpoint answers with validated citations | built: `07_api.py`, routes `/ask`, `/confirm`, `/runs/{id}`, `/health`, `/`. Never run against a live model here |

## The numbers that are real

| number | value | where it came from |
| --- | --- | --- |
| tests | 1158 pass, 0 fail | `python -m pytest -q` at commit `166f7e2`, 21 Dec 2026 |
| entity precision | 0.969, 63 of 65 produced correct, 2 wrong, 66 missing | `evals/accuracy-2026-12-20.md`, sheet `evals/accuracy-2026-12-20-items.csv`, commit `ed3321e` |
| entity recall | 0.488 | same |
| relationship precision | 0.452, 14 of 31 correct, 17 wrong, 0 missing | same |
| relationship recall | 1.000, inside the records scored | same |
| the accuracy sample | 30 of 66 judgeable records, one reader, 10-K only | same |
| records in the 20 Dec run | 77 | that run's `data/extraction_phase/records.jsonl`, counted 21 Dec |
| records outside the accuracy sheet | 11, all from the older chunk config `04e605fe` | same file |
| registrant id before the repair | `aapl` 3, `apple_inc` 36, no registrant 38 | `repair_registrant.py` on those 77 records, 21 Dec |
| registrant id after the repair | `aapl` 39, 55 edges moved, 36 records repaired | same |
| the question set | 22 rows: 2 examples, 20 filled, 14 one-hop and 6 two-hop, 2 unanswerable | `app/extraction/questions.json` |
| evidence phrases found | 18 of 18 that carry one, in the 20 Dec corpus | `check_questions.py` against that run's `chunks.jsonl`, 21 Dec |
| the corpus | 10 companies | `configs/companies.json` |
| the vocabulary | 8 entity types, 9 relationship types, no PERSON | `app/extraction/vocabulary.json` |

Not measured, and not to be quoted as a result:

- Resolution quality. The merge pairs sheet exists and is unfilled: `evals/merge-pairs.csv`.
- The graph itself. No measure of it exists.
- Answer accuracy on either path. Neither has run against a live model.
- Latency and cost of a real run. `08_budget.py` computes them from a trace, and no trace of a full corpus run exists.
- Recall at k for either vector path.
- Whether `05 --write` has ever written to a live Neo4j.

## Repairing a records file without a model call

`repair_registrant.py` reads an existing `records.jsonl`, finds the registrant in each record by the filing company's name, sets its id to the slug of the ticker, and moves the edges that pointed at the old id. Nothing else changes, and the input file is never written to: it writes `records_repaired.jsonl` next to it.

    python app/extraction/repair_registrant.py --records data/extraction_phase/records.jsonl
    python app/extraction/repair_registrant.py --records data/extraction_phase/records.jsonl --dry-run

Each record is printed with its id before, its id after, the edges moved, and the version it carries. A repaired record is marked `prompt_version: canonical-id-v16-repaired` in its metadata, so it is never mistaken for a freshly extracted one. An untouched record keeps the version it had. A record with no registrant entity, or with two, is left alone and reported: this pass never adds or removes an entity or a relationship.

## Where the rest of the code is

Helpers beside the numbered stages, one job each:

- `extract_prompts.py`: the system prompt, the JSON schema, the caps, `PROMPT_VERSION`.
- `extract_client.py`: the request envelope, system message plus the chunk.
- `extract_answers.py`: pre-flight screening, the validator, the registrant rule.
- `extract_run.py`: calls, retries, breaker, cache, locked writes.
- `company_names.py`: ticker and cik to the filing company's name.
- `result_cache.py`: the cache key and the local store.
- `qa_support.py`: the embedding call, the vector file, the settings in `configs/qa.yaml`.
- `ask_paths.py`, `score_support.py`, `step_files.py`: the question set, the scoring rules, the file loading for 12 and 13.
- `check_questions.py`: the read-only pre-flight for the question set.
- `vocabulary.json`: the closed type lists. `questions.json`: the question set.

## Older notes, kept as they were

These sections describe the older `pipeline` package, the golden-run scripts and the observability layer. They are not part of the numbered stages above. Nothing in them changed.

## Run observability

The architecture remains extraction, separate entity resolution, then source-reviewed Neo4j loading. No graph writes happen in the extraction runner.

## Modules

- `providers.py`: bounded synchronous HTTP transport, no hidden SDK retries.
- `pipeline.py`: existing immutable job contract, validation, budgets and CLI dispatch.
- `async_runner.py`: async orchestration around the bounded transport using `asyncio.to_thread`; one request in flight. This is not a parallel worker pool or native async HTTP client.
- `failures.py`: categories and retry/stop decisions.
- `observability.py`: local durable correlated event/span records and tested secret scrubbing. This is not the OpenTelemetry SDK or OTLP export.
- `reporting.py`: evidence aggregation and derived report refresh.
- `dashboard.py`: local HTML presentation, no external resources.
- `recovery.py`: source-reviewed replay preparation into a new immutable job.

## Reports, separate from code

Each invocation of the new CLI `run` path creates a new `reports/<run-id>/` directory:

- `manifest.json`: run/trace identity and source job binding.
- `events.jsonl`: append-only lifecycle events.
- `spans.jsonl`: append-only completed local spans with parents, status and duration.
- `dead-letter.jsonl`: failure category and pointers to saved job evidence, when a failure occurs. It deliberately does not duplicate source text or provider responses.
- `summary.json`: this invocation's operational counters, explicit denominators, token coverage and latency sample statistics.
- `quality.json`: not measured unless source-bound reviewed labels are supplied. Job quality and this invocation's speed have different scopes.
- `dashboard.html`: open in a local browser; refreshes every ten seconds. Derived files refresh after attempts and run termination. No network server or backend is needed.

Job evidence remains in `data/<job>/` or the job path explicitly selected by the user. Old evidence is never moved or overwritten. An absent dead-letter file means no dead-letter entry was written, not proof the run succeeded. A hard process kill may leave an attempt started without a finish. Disk failures can prevent logging; no lossless guarantee is made.

The dashboard's detailed lists show the latest 100 rows, while JSON/JSONL files retain the full run. Raw source/output stays in the immutable job and is not exported by this code. Scrubbing masks configured keys and common key shapes, not every possible secret encoding. Do not share raw job evidence without review.

## Retry and stop policy

- HTTP 429, auth/access denial, refusal/safety blocks and ambiguous transport outcomes stop immediately. No automatic fallback around them.
- Selected known 5xx failures and schema/evidence-invalid returned text can use the immutable job's bounded retries, then explicitly authorized fallback.
- Empty structured results can be valid. Source length is not a truth label.
- Missing/unusable output and provider-declared output truncation stop for review, rather than hiding a cause with a new provider.
- `Retry-After` above the configured bounded wait stops; unparseable values do not permit retries.
- Total call cap includes saved previous claims, retries and fallback. Reservations and pacing are restored across restarts.
- Cancellation waits for an active bounded transport to finish before releasing the job lock. Force-killing the process is different; unknown claims block resubmission.
- The new async path only accepts verified zero-price/no-billing snapshots; OpenRouter requires an explicit `:free` model. This is a local guard, not a substitute for verifying the actual account or a provider-side billing cap.

Concurrency is intentionally one. Higher concurrency is rejected until account-wide quotas and stop behavior are verified. No quota, daily-cap reset, price, or total runtime is inferred from example config files.

## CLI integration

Keep the existing entry point: `python scripts/run_extraction.py phase1 ...`.

- `run` uses the async runner. Existing prepare/report/budget/resolve/graph/write stages remain separate.
- `--reports-root` selects the generated reports root (default `reports`).
- `dashboard --job ... --run-report ... --labels ... --output ...` can refresh derived views with optional source-bound labels. The output path must be new, just like other CLI outputs.
- `replay-prepare --job ... --dead-letter ... --replay-reviews ... --new-job ... --output ...` only prepares a new job, no inference. The target job directory must not already exist.

Replay reviews are a JSON mapping keyed by chunk ID. Each selected entry needs `reviewed: true` and `source_binding` equal to `identity([original_plan_hash, chunk_id, original_source_text])`, using the project's identity function. The command rechecks the saved actual attempt, not just editable dead-letter flags. Systemic/ambiguous failures and unresolved claims cannot pass. Replay retains pricing/cost ceilings but does not create new spending approval; a later run still needs current account, quota and authorization checks.

## What metrics mean

Request latency includes known finished failures. Cache hits and checkpoint skips have separate counts and are excluded from request latency. Missing durations are not zero. Schema validity is a fraction over finished attempts and does not mean factual accuracy. Retry rate counts additional same-provider attempts within this invocation over finished attempts. Cross-invocation retries remain visible in durable attempt numbers, not silently assigned to this run.

Provider-reported usage fields only are counted. Missing token fields stay null, with known subtotals and coverage displayed separately. Provider-specific reasoning-token inclusion may differ. Costs stay unreconciled without billing evidence. Averages or p95 from a small sample do not establish exact full-corpus cost/runtime. Fallback is a selected hard subset, not a fair model comparison. Existing matched-comparison jobs remain independent.

## Validation before a future real run

Run offline tests first. Verify laptop file state before applying replacements. Then verify exact current model/account quotas, free-tier/no-billing state, token ceilings and new-job pricing. Use a small approved pilot followed by a separately approved canary only after review. Do not force live failures with bad credentials or tiny timeouts. No full-corpus execution, hosted backend, telemetry export, model change or graph loading is implied by this implementation.

## Scoring a golden-20 run (scripts/score_golden_run.py)

Offline scoring of one saved run folder against reviewed labels. Entities get two separate views (name-only: a match shares any normalized name or alias with a reviewed label; typed: the entity_type must also match, so a type mismatch is never silently counted correct). Relationships score separately against reviewed (source, target, type) triples, alias-resolved. Names, aliases, types and quotes are normalized (whitespace squashed, case folded) before matching.

Labels may be incomplete, so an unmatched prediction is a false positive only when the reviewer marked that chunk's labels complete; under incomplete labels it is an unverified extra, reported outside precision and never called a hallucination. Every prediction carries two mechanical review signals, evidence_verbatim (the quote appears in the chunk text) and name_present (the name literally appears); neither is a correctness verdict: a name can be absent yet valid (normalization, abbreviation), and two present names prove nothing about a claimed relationship. There is no hallucination rate from lexical proxies. A chunk with complete, empty labels is the noise case, where every prediction counts. Chunks without labels are skipped and listed, never scored as zero. The score is written as a new `score-<timestamp>.json` inside the run folder and never overwrites.

IMPROVE notes, not done yet:
- Alias handling comes from the labels file only; a shared alias table from entity resolution would catch more matches.
- No per-entity-type breakdown yet.
- Relative-to-reference-model gating (Tanya's >=90% of reference F1 rule) is not implemented; it needs a defined reference run first, and reference output is not ground truth.
- Cross-model comparison across run folders is manual for now.

## Golden-run tracing and operations summary (28 Nov)

Two additions, both offline-friendly and both leaving `metrics.jsonl` as the durable record.

**Operations summary** - `python scripts/summarize_golden_run.py RUN_FOLDER` prints and saves `summary-<timestamp>.json`: first-pass schema rate (denominator counts every attempted chunk, failed calls included), token totals with a per-1,000-chunk projection, latency with the slowest chunks, served-provider distribution, and a per-category breakdown (the runner now records each chunk's `golden_category` on its metrics row). Cost uses provider-reported numbers only: unreported rows make the total "unknown", reported zeros stay zeros (free models report 0), and no percentage saving is ever computed because there is no reference run. Served-provider counts describe routing, never failover - the runner has no failover logic.

**OpenTelemetry tracing** - optional and off by default. Install the extras (`pip install -r requirements-observability.txt`), start a local Phoenix (`phoenix serve`, UI plus OTLP HTTP on http://localhost:6006), then set `"telemetry": {"enabled": true}` in `configs/golden_extraction.json`. Each chunk attempt exports one `golden_extraction.chunk` span with metadata only: ids, category, tokens, cost, latency, served provider, schema result, extraction counts, mechanical check tallies (problems, grounding holds) and a classified error label (`http 429`, `schema validation failed`) - never chunk text, prompts, answers or keys. Semantic grounding is marked `not_reviewed` on every span; reviewed quality stays with the scorer. Any telemetry setup or export failure prints a warning and the run continues unaffected. Install/runtime guidance checked 2026-11-28 against opentelemetry.io (Python exporters) and arize.com/docs/phoenix/get-started. Phoenix runs locally (no account, no key) but is a heavier install; on the 4 GB laptop treat it as a viewer to start only while looking at traces - actual performance there is untested, not a measured claim.

**Scorer additions (28 Nov)** - the score report now also carries `quote_containment` (the share of ALL predictions whose evidence is a verbatim quote; mechanical, explicitly not semantic grounding) and `noise_review` (false extractions counted only on chunks whose reviewed labels are complete AND empty - certified noise; boilerplate-category chunks without such review are listed as uncertified, never judged).

## From records to one answered question (the Phase 1 finish line)

Four steps after extraction, three commands. Each one reads what the previous wrote.

    python app/extraction/04_resolve.py
    python app/extraction/05_write_graph.py
    python app/extraction/06_agent.py --question "Which companies does Microsoft name as customers?"

- **04 resolve** reads `data/extraction_phase/records.jsonl`, writes `entities.json` and a resolution report. It needs `sentence-transformers` and downloads `all-MiniLM-L6-v2` once, about 90 MB; without it the step stops and says so rather than pretending name-only matching is resolution. Two mentions merge when the name, the type and the filing company agree, or when their name-and-description vectors reach 0.85; different entity types are never merged.
- **05 write graph** reads the records and `entities.json` and writes `graph_nodes.json`, `graph_edges.json` and `graph_plan.json`. Without `--write` it touches no database: the answer step reads the edge file, so Neo4j is optional for answering questions. `--write` needs a running Neo4j and is the only step that can change one.
- **06 agent** reads `chunks.jsonl`, `entities.json` and `graph_edges.json`, and answers one question through a small tool loop: `graph_lookup` walks up to two hops from the entities the question names, `vector_search` and `fetch_chunk` cover passages. Every claim's evidence must appear in what the tools returned, or the answer is rejected. It needs `live_authorized: true` and a free-tier key, and writes `agent_runs.jsonl`, `agent_conversation.json` and `agent_memory.json`.
- **07 api** is the same loop behind a page: `python -m app.extraction.07_api`, then open 127.0.0.1:8000. `GET /health` reports the five things that have to be true, one line each.

A question can only be as good as the graph under it: with a few dozen records the graph is a handful of nodes, and the answer is a demonstration, not a result.
