# The clean numbered pipeline

One readable top-to-bottom sequence: pick the corpus, chunk it, extract, resolve
entities, build the graph, score it. Each stage is one numbered file in this
folder and runs on its own.

This folder is new code beside the existing pipeline. Nothing in `app/`,
`scripts/` or `configs/` was changed, and no stage reads an older run's results,
cache, dead letters or labels.

## Run order

```
python pipeline/01_fetch_filings.py
python pipeline/02_chunk_filings.py
python pipeline/03_extract.py
python pipeline/04_resolve_entities.py
python pipeline/05_build_graph.py
python pipeline/06_evaluate.py
```

Before stage 01, put `EDGAR_USER_AGENT=Your Name your@email` in `.env`; SEC asks
every client to identify itself.

Before stage 03, three things:

- `.env` holds the provider keys the branch already uses.
- Redis is running (Windows: Memurai, or Redis inside WSL).
- `live_authorized: true` in `configs/backend.yaml`. The pipeline never flips
  that flag itself; stage 03 refuses to send anything while it is false.

Stages 04 to 06 need no Redis and no key: they read the files stage 03 wrote.

## What each stage does

| file | reads | writes | reuses |
| --- | --- | --- | --- |
| `01_fetch_filings.py` | `pipeline/corpus.json` | `data/clean_pipeline/corpus_manifest.json`, the filings | `app/corpus/edgar.py` |
| `02_chunk_filings.py` | the manifest, the filings | `data/clean_pipeline/chunks/chunks.jsonl` | `app/corpus/filling_parser.py`, `app/corpus/chunking.py` |
| `03_extract.py` | the chunks, `configs/backend.yaml` | `data/clean_pipeline/extraction/records.jsonl`, `run_report.json`, the run folder | `app/extraction/backend_runner.py` and everything it already uses |
| `04_resolve_entities.py` | records | `data/clean_pipeline/graph/entities.json` | `app/graph/construction.py` (`resolve`) |
| `05_build_graph.py` | entities, records | `data/clean_pipeline/graph/nodes.json`, `edges.json`, and `neo4j_plan.json` when a review file is given | `app/graph/construction.py` (`graph_plan`) |
| `06_evaluate.py` | chunks, records, optional labels | `reports/clean_pipeline/eval_report.json` and `eval_report.md` | `app/evaluation/extraction_benchmark.py` |

`pipeline/support.py` holds the paths and the JSON helpers the stages share.

## The corpus, and why it is this corpus

Three companies: Microsoft (CIK 0000789019), NVIDIA (CIK 0001045810), Advanced
Micro Devices (CIK 0000002488). Each company's latest 10-K, plus 8-Ks from the
same three, 8 to 12 in total.

The mix is deliberate. A 10-K Item 1 Business section names segments, products
and competitors, which gives the graph structure. An 8-K Item 1.01 material
agreement is where a counterparty is actually named, which is where a
cross-company edge can come from.

Three honest limits, written down because they shape the result:

- **Customer disclosure is conditional.** Item 101(C)(1)(vii) only requires a
  customer to be named when it is material, and many filers anonymise customers
  on purpose. Company-to-company edges will be sparse, and a small graph is the
  expected outcome rather than a bug.
- **Only each filing's primary document is downloaded, not its exhibits.** The
  agreement itself usually sits in an exhibit, so a counterparty reaches the
  corpus only when the 8-K body names it.
- **Microsoft filed no 8-K with Item 1.01 inside the recent submissions window**
  when this corpus was planned (checked 2026-12-13). Its 8-Ks therefore fall
  back to the most recent filings of any item type, and stage 01 records which
  rule chose every filing in the manifest.

Selection rules, all in `pipeline/corpus.json`: the latest 10-K per company; 8-K
candidates whose reported items include 1.01, then the most recent others, filed
within the last three years, up to six candidates per company; then the final
eight to twelve, preferring a filing that names another company in the set, then
a material agreement, then the newest.

The build on 2026-12-13 produced 15 filings (3 10-Ks, 12 8-Ks) and 472 chunks,
about 285,000 estimated tokens. In that build none of the chosen 8-Ks named
another company in the set; the three 10-Ks each named the other two, in their
competitor lists.

## The prompt

Stage 03 sends the prompt the tested backend already sends:
`app/extraction/pipeline.py`, `PROMPT_VERSION = 'expanded-source-v3'`, the
`PROMPT_RULES_V3` rule block, assembled by `build_prompt()`, with the one-line
section header when `section_aware` is true. The run report records that source
on every run, so the prompt behind a run is never a guess.

The strongest prompt in the repo is the other one: `golden-fewshot-v5` in
`app/extraction/golden_prompt.py`, with its worked examples in
`configs/golden_fewshot_examples_v5.json` (Tanya's own prompt of 27 November,
adapted and approved by her). It is not used here for three reasons, and this is
a decision to make on purpose rather than by accident:

- it is wired to the golden-20 evaluation client (`app/extraction/golden_openrouter.py`),
  which has no cache, no fallback and no rate limiting;
- its framing says 10-K, while this corpus also holds 8-Ks;
- its worked examples add prompt tokens to every request, which matters on a
  free tier with a small per-minute token cap.

Using it in stage 03 means changing `backend_runner.py` to accept a prompt
builder. That file is tested and this pipeline was told not to edit it, so the
choice stays open rather than being made silently.

## No dependence on older results

- The cache prefix is `cleanpipe`, from `pipeline/corpus.json`. Every Redis key
  this pipeline owns (cache, locks, counters, daily caps, dead-letter queue) sits
  under that prefix.
- `labels_path` is forced to `None`, so no older label file is read.
- Output goes only to `data/clean_pipeline/` and `reports/clean_pipeline/`.

## What each run reports

Stage 03 writes `run_report.json` next to the run folder. The four things the
pipeline has to make visible are all in it:

**Schema errors.** Every rejected answer is counted by reason, with the chunk id
kept in the run folder's `raw-failures.jsonl`. The reasons are re-derived offline
from the saved raw answer, so no extra request is spent. The report carries
`attempts`, `schema_error_attempts`, `schema_error_rate`,
`chunks_with_a_schema_error`, `chunks_repaired_after_one_retry`, `repair_rate`
and `by_problem`. The repair attempt is the tested one: the same prompt plus the
validation message, once per provider.

**Tokens.** `by_provider` gives input and output separately, per provider, with
the average per call. `by_stage` says which stage spends tokens (only 03 does)
and that the other five spend none. `per_chunk_average` is the number a bigger
corpus is priced from. Provider counts are cumulative under the cache prefix, so
a resumed run reports the whole corpus; `this_run` gives this sitting's requests
and cache reuse.

**Rate limits.** `rate_limits.by_provider` counts waits and total seconds each
provider spent inside its own RPM or TPM window, and `total_wait_seconds` adds
them up. A daily cap is a stop with a reason in `stopped_early`, not a failed
chunk, and `daily_cap_hits` lists where it happened.

**Evals.** Stage 06 writes per-field precision and recall, quote containment, the
empty rate and coverage to `eval_report.json`, and the same numbers as a markdown
table in `eval_report.md` for a README. Without a labels file the precision and
recall stay "Not measured" instead of turning into a made-up number.

## Edge cases, each with a defined outcome

`run_report.json` carries these as a table with the count this run produced:

| case | outcome |
| --- | --- |
| valid but empty answer | stored as empty, counted separately, never dead-lettered |
| duplicate result for one chunk | a cache lock lets one writer through, the second is skipped |
| answer for a chunk id that was not requested | refused by the `source_chunk_id` check, counted as a schema error |
| HTTP 200 with unparseable JSON | schema error, one repair attempt, then the next provider |
| provider rejects the model id | that provider is dropped for the run, the reason is reported |
| daily cap mid-run | stop with a reason, finished chunks saved, unstarted chunks wait |
| partial batch | the batch fills what it can, the rest goes through the single-chunk path |
| cache hit, or a resumed run | a chunk with a stored result is reused and never sent again |

## The graph and the Neo4j plan

Stage 05 always writes the graph document: one node per proposed entity, one edge
per extracted relationship, each edge keeping its chunk id, its verbatim evidence
and the filing it came from. That file is what a person reviews.

The Neo4j plan is written only from a review file, because
`app/graph/construction.py` refuses to build write statements for an entity or an
edge that nobody marked as supported by its source. That refusal is kept, not
worked around.

```json
{
  "merges": [],
  "reviews": {
    "<chunk id>": {
      "entities": {"<identity of the entity dict>": true},
      "relationships": {"<identity of the relationship dict>": true}
    }
  }
}
```

`identity` is `app/evaluation/extraction_benchmark.identity`. Every entity and
every edge of a chunk needs a `true` mark, or the plan is not written and the
reason is printed.

## Files and folders

```
data/clean_pipeline/filings/raw/<TICKER>/     downloaded filings and sidecars
data/clean_pipeline/corpus_manifest.json      what was chosen and why
data/clean_pipeline/chunks/chunks.jsonl       one chunk per line
data/clean_pipeline/extraction/records.jsonl  every saved result, accepted or empty
data/clean_pipeline/extraction/run_report.json
data/clean_pipeline/graph/                    entities, nodes, edges, plan
reports/clean_pipeline/extraction/backend-<id>/  the runner's own run folder
reports/clean_pipeline/eval_report.json|.md
```

`data/` and `reports/*/` are already in `.gitignore`.

## What is proven, and what is not

Proven here on 2026-12-13: stage 01 and stage 02 ran against live SEC EDGAR and
produced the 15-filing, 472-chunk corpus described above; stages 03 to 06 are
covered by offline tests with fake providers and an in-memory cache, including
one end-to-end test that runs 03 to 06 in sequence; the whole repository suite
passes.

Not proven here, and to check on the laptop: Redis or Memurai actually running;
her real provider keys and free-tier limits; whether a free model returns a valid
answer at all (no live call was made from this side); Windows paths; and how long
a real 472-chunk run takes at her caps.

## Style

Plain functions with type hints, guard clauses instead of nesting, one-line
comments that say why, no lambdas, no inheritance, no banner comments, no file
over about 600 lines. A reader should be able to follow a stage from the top down
without jumping into `app/`.
