# Extraction phase (numbered steps) and run observability

## The numbered extraction phase

Five numbered steps, run in order: extract, then resolve, then write the graph.

| step | file | what it does |
| --- | --- | --- |
| 01 | `01_select_chunks.py` | selects the chunks and writes `data/extraction_phase/chunks.jsonl` plus `selection_manifest.json` |
| 02 | `02_extract.py` | prepares the chunks, then extracts them per provider and writes `records.jsonl`, `trace.jsonl` and `run_state.json` |
| 03 | `03_report.py` | writes `reports/extraction_phase/report.md` and `report.json` |
| 04 | `04_resolve.py` | merges the per-chunk entities into one entry per real entity and writes `entities.json` plus `reports/extraction_phase/resolution.md` |
| 05 | `05_write_graph.py` | writes the plan, the node rows and the edge rows; with `--write` it writes them to Neo4j |
| 06 | `06_agent.py` | answers one question through a step budget: graph lookup, vector search and chunk fetch, with an evidence gate on the answer |
| 07 | `07_api.py` | serves the loop over HTTP with one page: `/ask`, `/health`, `/runs/{id}`, `/confirm` |
| 08 | `08_budget.py` | reads the trace and the run state and prints tokens, requests and wall clock per chunk, per document and for a whole corpus, with the paid-equivalent price and the caching rule |
| 09 | `09_embed_chunks.py` | embeds every chunk once through Gemini's embedding endpoint and saves the vectors to `data/extraction_phase/chunk_embeddings.json`, keyed by chunk id |
| 10 | `10_retrieve_chunks.py` | embeds one question and prints the five nearest chunks with their cosine scores; writes nothing |
| 11 | `11_answer_question.py` | retrieves five chunks, asks the model at temperature zero, and refuses the answer unless every chunk id it cites is one of those five |

```
python app/extraction/01_select_chunks.py --tickers MSFT,NVDA --years 2026
python app/extraction/02_extract.py --concurrency 4
python app/extraction/03_report.py
python app/extraction/04_resolve.py
python app/extraction/05_write_graph.py
python app/extraction/06_agent.py --question "Which companies does Apple depend on?"
python -m app.extraction.07_api
python app/extraction/09_embed_chunks.py
python app/extraction/10_retrieve_chunks.py --question "Which companies does Microsoft name as customers?"
python app/extraction/11_answer_question.py --question "Which companies does Microsoft name as customers?"
```

### Repairing a records file without a model call

`repair_registrant.py` reads an existing `records.jsonl`, finds the registrant in each record by the filing company's name, sets its id to the slug of the ticker, and moves the edges that pointed at the old id. Nothing else changes, and the input file is never written to: it writes `records_repaired.jsonl` next to it.

```
python app/extraction/repair_registrant.py --records data/extraction_phase/records.jsonl
python app/extraction/repair_registrant.py --records data/extraction_phase/records.jsonl --dry-run
```

Each record is printed with its id before, its id after, the edges moved, and the version it carries. A repaired record is marked `prompt_version: canonical-id-v16-repaired` in its metadata, so it is never mistaken for a freshly extracted one; an untouched record keeps the version it had. A record with no registrant entity, or with two, is left alone and reported: this pass never adds or removes an entity or a relationship.

Step 07 needs FastAPI and uvicorn, already in `requirements.txt`. The file name starts with a digit, so `uvicorn app.extraction.07_api:app` is not the way to start it: `python -m app.extraction.07_api` works because the module runs uvicorn itself on 127.0.0.1:8000. `python -m uvicorn app.extraction.07_api:app --port 8000` also works if the app is already importable in the environment.

The API adds no answering logic: every route calls step 06's own functions. `POST /ask` returns the answer, the evidence chunk and entity ids, the stop reason, the steps used and the run id; an answer that failed the evidence gate, or a loop that ran out of steps, comes back as 422 with the reason rather than an empty body. `GET /health` reports five booleans with a line each: the graph file, the entity file, the chunk vectors, whether sentence-transformers imports, and whether a provider key is set. `GET /runs/{run_id}` returns one record out of `agent_runs.jsonl`. `POST /confirm` finishes a run that stopped at the gate: `/ask` returns 409 with the action it wants to take, and nothing that writes or spends runs until that confirmation arrives for the same run id. The page at `/` is one file with no framework, no build step and no CDN.

Step 04 needs `sentence-transformers` and the model `sentence-transformers/all-MiniLM-L6-v2`. The first run downloads it once, about 90 MB; after that it runs on the CPU. Vectors are cached in `data/extraction_phase/embeddings.json`, so a second run embeds only new text. If the package is missing, the step stops and names it rather than falling back to name-only matching.

Step 08 is the budget. It measures the newest run in `trace.jsonl` only, because the trace is append only and a figure taken over three generations would describe no run that happened. From that run it prints tokens in and out per chunk, requests per chunk including retries, and the wall clock from the first request to the last answer, which already includes the waiting the pacer did. It then costs a document of a given number of chunks, projects the whole corpus (300 and 1,887 by default, `--chunks` for others), and puts a dollar figure on the tokens at the published price with the page and the day it was read; that figure is labelled the paid equivalent because the free tier charges nothing for input or output. It also states the answer cache rule and what a re-run of the same corpus saves. Nothing is called and nothing is written.

Steps 09, 10 and 11 are the short question-answer path, and they need no database and no new dependency: 09 reads the chunk ids out of `records.jsonl` and the text out of `chunks.jsonl`, calls `gemini-embedding-001` once per chunk, and saves each vector under its chunk id together with a hash of the text it came from, so a second run embeds only what is new and a chunk whose text changed is embedded again; the file is rewritten after every chunk, so an interrupted run keeps its work. 10 embeds the question as a query and compares it with every saved vector by plain cosine similarity in Python, printing the top five with scores. 11 sends those five chunks and the question to the free-tier model at temperature zero and asks for one JSON object, `{"answer": ..., "chunk_ids": [...]}`; it then checks the cited ids against the five that were actually retrieved, and if one cited id is outside them the answer is refused and the refusal is printed as the result with exit code 1. An answer that cites no chunk is printed as no answer, exit code 2, because nothing traces it to the passages. Settings live in `configs/qa.yaml` with the pages and the day the model id and the two task types were read; changing the embedding model means running 09 again, since vectors from two models cannot be compared. The three steps print the path of anything they write, and 09 and 11 print what they are about to call before calling it.

Step 06 is the agent loop. Each step the model picks graph_lookup, vector_search or fetch_chunk; every tool returns text with the chunk ids and entity ids it used. vector_search returns the top hits first and then, marked as neighbours, the chunk before and after each hit in its own document, read from the position in the chunk id rather than searched for; neighbours are capped at one each side per hit, never scored, and evidence quoted from one passes the gate. An answer is accepted only when every claim's evidence sentence appears in that text and every cited chunk id was returned by a tool, so an answer that invents evidence is rejected and the loop goes on. It stops on an accepted answer, on the step budget, or when a tool returns nothing twice, and the record names which: `no_usable_step` when the model never produced a step the parser accepts, `no_evidence_retrieved` when no tool returned a chunk, `answer_rejected` when every answer failed the evidence gate, and the printed record carries the first parser problem or the last rejection so the cause is read rather than guessed at. Before the first step it prints what it loaded, with the path and the count for the chunks, the entities, the edges and the vectors, plus the entities and edge types the graph holds, so a graph that cannot answer is visible before the budget is spent; a missing chunk file, entity file or embedding model stops the run there instead of looping eight times. The step call asks the provider for JSON without a strict schema, because a step is a choice between a tool call and an answer and no single schema expresses that choice. `gate_action` is the one gate for anything that writes or costs: without `--confirm-write` it asks instead of acting. Runs go to `agent_runs.jsonl`, append only; the last few turns go to `agent_conversation.json`; facts go to `agent_memory.json` only when added with `--remember --from-chunk`. It uses the free-tier provider already in `configs/backend.yaml` and the same local model step 04 uses for vectors.

Step 05 is a dry run unless `--write` is passed, so nothing touches a database by accident. A dry run writes `graph_plan.json`, `graph_nodes.json` and `graph_edges.json` under `data/extraction_phase/`. `--write` reads `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD` from `.env` or the environment, a value already exported wins over the file, and the password is never asked for in chat. The write uses MERGE with a uniqueness constraint on the entity id, so re-running it updates the graph instead of duplicating it.

`--list-sections` prints every distinct section value with its count, per filing type, plus how many chunks carry no section value, and then what the target list in `TARGET_SECTIONS` (10-K items 1, 1A, 7 and 8-K items 1.01, 2.02) would keep. It reads only and writes nothing, so it is the first command to run when the section labels are unknown. `--sections` takes a comma list of those values, matched exactly against the chunk's `item_id` after trimming and case folding, and filters before the cap so the cap applies to what survives. With no `--sections` the selection is exactly what it was before.

`--max-chunks` keeps whole chunks in file order, so it can stop partway through a filing. When it does, step 01 prints which filing it cut and at which chunk, and records the same in `selection_manifest.json` as `truncated_filing`; a half filing is visible rather than silent.

For a pilot, `--per-form N` takes up to N chunks of each filing type, skipping the chunks already recorded and the boilerplate ones, so every slot in the sample is a real call and the relationship yield is split across the forms. `--limit N` instead takes the first N chunks of the file, whatever their form.

Helpers beside them: `extract_prompts.py` (the static system prompt, the JSON schema, the caps), `extract_client.py` (the request envelope: system message plus the chunk), `extract_answers.py` (pre-flight screening and the validator), `extract_run.py` (calls, retries, breaker, locked writes), `result_cache.py` (cache key and local store), `vocabulary.json` (the closed type lists).

The record written for a chunk is her structure exactly: `metadata` (filled from the chunk record, not by the model), `entities` with `canonical_id`, `canonical_name`, `aliases`, `type`, `description`, and `relationships` with `source`, `target`, `type`, `evidence`, `fiscal_year`, `source_chunk_id`. There is no confidence field. The per-call facts (provider, tokens, latency, cache key) go to `trace.jsonl`, joined by chunk id.

The output cap is `MAX_OUTPUT_TOKENS = 1500` in `extract_prompts.py`, sized for eight entities with descriptions and aliases plus twelve relationships each carrying an evidence quote. A provider's own ceiling in `configs/backend.yaml` wins when it is smaller, and step 02 prints which applied. An answer cut off at the cap - finish reason `length`, or a provider error naming max completion tokens - is retried once at double the cap (never past that ceiling) and counted as "truncated, retried at a higher cap"; a second truncation is a failed call, not a schema failure. The input slice, the entity and relationship caps and the prompt are unchanged.

The evidence check compares the quote and the chunk after both are put in the same form: whitespace collapsed, curly quotes and dashes as ASCII, spaces removed before punctuation and between digits. That is what a PDF-extracted "April 2 8 , 2022" does to a sentence, and a model tidies it when it quotes, so without this a true quote was rejected and its whole record with it. The words, their order and their case must still match: it is not a fuzzy match. A rejected relationship rejects its record, so step 02 counts both reasons a run can end with no relationships: an answer with entities but no relationships, and relationships rejected for evidence.

A 429 is handled by the limit it names, not by the status code alone. The body and the retry-after header say whether a per-minute limit (RPM, TPM) or a per-day limit (RPD, TPD) was hit: a per-minute one is waited out and never trips the breaker, a per-day one stops that provider for the run. After five per-minute limits in a row the provider is set aside for the run without tripping the breaker, and its chunks go to the next provider. When the response says nothing usable, it is treated as per-minute, because a wrongly retried call costs one request and a wrongly tripped breaker costs the run. The classification is on each trace row and counted separately in the report.

Two modes. `chain` (the default) fills one corpus: the first provider takes chunks until its cap or breaker stops it, then the next provider takes what is left. `compare` sends every chunk to every provider and writes one records file per provider, which is the only way the provider columns are comparable.

Step 03 prints relationship yield twice, and the two are not the same number. "Every record in the file" averages everything ever written, so it can mix prompt versions; it names the versions it is mixing, from the trace. "This run only" is the records this run wrote under the current prompt version, split by filing type, with the format probe counted apart from the extraction calls. Use the second one to judge a pilot. Step 02 prints the same block, so a pilot can be read without running step 03.

**This phase is self-contained.** Nothing under `app/extraction/` imports the `pipeline` package, so it runs on a checkout where the `pipeline` directory is not there at all. `01_select_chunks.py` carries its own copy of the selection rules that stage `pipeline/01b_select_existing.py` also uses; `tests/test_extraction_phase.py` compares the two copies on the same file and fails if they ever disagree. Do not reconnect them.

Because the prompt and the schema are her new ones, these numbers are not comparable with her older 12,000-chunk run or with stage 04.

## Known limitations

- The ontology has no PERSON type. A person named in a filing is forced into the nearest available type, usually ORGANIZATION. That is a deliberate choice with a known cost, not an oversight.
- A self-reference such as "The Company" or "the Registrant" is renamed to the ticker's canonical id at extraction time, so the registrant never becomes its own node. A separate entity for the registrant's legal name is left to entity resolution.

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
