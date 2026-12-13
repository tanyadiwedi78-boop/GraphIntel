# The clean numbered pipeline

One readable top-to-bottom sequence: pick the corpus, chunk it, drop the
boilerplate, extract, verify, resolve entities, build the graph, score it, then
answer a question two ways and compare. Each stage is one numbered file in this
folder and runs on its own.

This folder is new code beside the existing pipeline. Nothing in `app/`,
`scripts/` or `configs/` was changed, and no stage reads an older run's results,
cache, dead letters or labels.

## Run order

There are two ways to get a corpus, and both end at the same file stage 03 reads.

**Select from her existing chunks** (no download, no new chunking):

```
python pipeline/01b_select_existing.py          # keep the 10-K and 8-K chunks
python pipeline/03_filter_boilerplate.py
python pipeline/04_extract.py --chunks 20     # the smoke run
python pipeline/04_extract.py                 # only if the smoke run says clean
python pipeline/05_verify_extraction.py
python pipeline/06_resolve_entities.py
python pipeline/07_build_graph.py
python pipeline/08_evaluate.py
python pipeline/09_ask.py                      # both paths, every question
python pipeline/09_ask.py --question "Which companies does NVIDIA name as competitors?"
python pipeline/10_compare.py                  # the scored comparison and its report
```

**Fetch and chunk a new corpus** (what stages 01 and 02 do):

```
python pipeline/01_fetch_filings.py
python pipeline/02_chunk_filings.py
python pipeline/03_filter_boilerplate.py
```

From stage 03 on, both paths are identical. Step one is the smoke run, so no
quota is spent on the corpus before the schema is proven on twenty chunks.

Stages 09 and 10 need one more thing than the earlier stages: a model key for
the answer call (the same provider chain as stage 04, first provider) and either
the local embedding model or a filled `embedding.gemini_fallback_model` in
`pipeline/ask.json`. They do not need Redis.

Before stage 01, put `EDGAR_USER_AGENT=Your Name your@email` in `.env`; SEC asks
every client to identify itself.

Before stage 04, three things:

- `.env` holds the provider keys the branch already uses.
- Redis is running (Windows: Memurai, or Redis inside WSL). Without it stage 04
  falls back to `data/clean_pipeline/cache/local-cache.jsonl` and says so; locks,
  counters and the breaker then live in that one process.
- `live_authorized: true` in `configs/backend.yaml`. The pipeline never flips that
  flag itself; stage 04 refuses to send anything while it is false.

The smoke run writes `extraction/smoke_report.json` and prints a verdict: how
many chunks came back with a valid record, the schema error rate, the tokens it
cost, and whether it is safe to proceed. It refuses to call a run clean if any
chunk produced no record, the schema error rate is above zero, or a provider was
dropped. Twenty valid records prove the schema holds; they do not prove the
extraction is accurate, which is stage 08's job.

Stages 05 to 08 need no Redis and no key: they read the files stage 04 wrote.

## Comparing providers on the same chunks

`scripts/extract_compare.py` runs one extraction over one selected corpus with
Gemini, Groq and OpenRouter, one provider at a time, and prints one table: chunks
attempted, valid, schema errors by reason, empty, retried, failed, tokens, wall
time and the two rates. The prompt builder, the JSON schema, the ontology and the
validation are imported from the same modules stage 04 uses, so the method is
shared rather than retyped, and the chunks come from stage 01b's own selection
rules.

```
python scripts/extract_compare.py
python scripts/extract_compare.py --tickers MSFT,NVDA --years 2026 --max-chunks 1200
```

It respects `live_authorized` in `configs/backend.yaml` and each provider's RPM
from the same file, caches answers by chunk text, prompt version and model id,
and writes `reports/extraction_compare/compare_report.json` and `.md`. One
difference from stage 04 worth knowing: it retries a transport, rate-limit or
server failure, but it makes no repair attempt after a schema failure, so a
schema error here is counted rather than repaired.

The model's JSON carries one field the shared schema does not: `mention_text`,
the exact words an entity is mentioned by in the chunk, checked verbatim here.
Evidence and confidence already exist on every entity and every relationship, so
nothing was added there. Every other field on a record is attached after the
call and is identical for all three providers: company, form, period, section,
chunk id, provider, requested and served model, tokens, latency, run id, cache
key, prompt and schema version, extraction timestamp. Because the prompt and the
schema changed, these numbers are not comparable with her older 12,000-chunk run
or with stage 04's report; the three providers are comparable with each other
because they send identical text.

## Two ways in: select, or fetch

**Select (`01b_select_existing.py`)** reads a chunks file that already exists,
keeps the rows whose `form` is 10-K or 8-K, and writes the pipeline's chunks
file. Nothing is downloaded and nothing is re-chunked, so the corpus is exactly
the text her older run produced, chunked the way that run chunked it. Flags:

| flag | meaning |
| --- | --- |
| `--chunks PATH` | the file to read (default `data/chunks/chunks.jsonl`) |
| `--tickers MSFT,NVDA` | keep only these tickers |
| `--years 2025,2026` | keep only filings filed in these years |
| `--max-chunks 800` | keep at most this many chunks, applied after the filters |

It prints the count at every step (rows read, kept by form, dropped for another
form, dropped for no form field, kept after the ticker filter, after the year
filter, after the cap), writes `selection_manifest.json` with those counts and
the list of filings kept, and never writes to the source file. A chunk with no
`form` field is counted and listed as such rather than dropped in silence, and a
duplicate chunk id stops the run before anything is written, because two
citations with one id would be ambiguous later.

**Fetch (`01_fetch_filings.py` + `02_chunk_filings.py`)** downloads filings from
SEC EDGAR, writes a corpus manifest saying why each filing is in the corpus, and
chunks them with the current chunker.

What the selection path loses, and this is the only thing it loses: the reason a
filing is in the corpus. Her old corpus was chosen by a different download run,
so nothing here can say whether a filing was picked as a material agreement, as
the latest annual report, or for some other reason. `selection_manifest.json`
records what was read, what each filter removed and which filings survived, and
says in its own `note` that the reasoning is not available on this path. Stage
01's `corpus_manifest.json` is that record for the fetched path.

## What each stage does

| file | reads | writes | reuses |
| --- | --- | --- | --- |
| `01b_select_existing.py` | an existing `chunks.jsonl`, by default `data/chunks/chunks.jsonl` | `data/clean_pipeline/chunks/chunks.jsonl`, `selection_manifest.json` | nothing: it reads rows and keeps the 10-K and 8-K ones |
| `01_fetch_filings.py` | `pipeline/corpus.json` | `data/clean_pipeline/corpus_manifest.json`, the filings | `app/corpus/edgar.py` |
| `02_chunk_filings.py` | the manifest, the filings | `data/clean_pipeline/chunks/chunks.jsonl` | `app/corpus/filling_parser.py`, `app/corpus/chunking.py` |
| `03_filter_boilerplate.py` | the chunks | `chunks_kept.jsonl`, `chunks_dropped.jsonl`, `filter_report.json` | nothing: new rules, one per furniture kind |
| `04_extract.py` | the kept chunks, `configs/backend.yaml` | `extraction/records.jsonl`, `run_report.json`, `smoke_report.json` with `--chunks`, the run folder | `app/extraction/backend_runner.py` and everything it already uses |
| `05_verify_extraction.py` | records, kept chunks | `extraction/verified.jsonl`, `verification_report.json` | `app/extraction/contracts.py` (squashing) |
| `06_resolve_entities.py` | verified records | `graph/entities.json` | `app/graph/construction.py` (`resolve`) |
| `07_build_graph.py` | entities, verified records | `graph/nodes.json`, `edges.json`, and `neo4j_plan.json` from a review file | `app/graph/construction.py` (`graph_plan`) |
| `08_evaluate.py` | kept chunks, verified records, the run reports | `reports/clean_pipeline/eval_report.json` and `.md` | `app/evaluation/extraction_benchmark.py` |
| `09_ask.py` | the question file, kept chunks, verified records, the graph | printed answers with evidence ids, `reports/clean_pipeline/ask_report.json`, `data/clean_pipeline/embeddings/` | `app/extraction/providers.py` for the answer call, `pipeline/embed.py` for vectors |
| `10_compare.py` | the question file, both paths | `reports/clean_pipeline/compare_report.json` and `.md` | `09_ask.py`, `pipeline/embed.py` |

`pipeline/support.py` holds the paths and the JSON helpers the stages share,
`pipeline/cache.py` holds the cache key and the local store, and
`pipeline/embed.py` holds the embedder, the vector cache and the similarity
ranking. `pipeline/ask.json` holds the settings for stages 09 and 10.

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
  when this corpus was planned (checked 2026-12-13). Its 8-Ks therefore fall back
  to the most recent filings of any item type, and stage 01 records which rule
  chose every filing in the manifest.

Selection rules, all in `pipeline/corpus.json`: the latest 10-K per company; 8-K
candidates whose reported items include 1.01, then the most recent others, filed
within the last three years, up to six candidates per company; then the final
eight to twelve, preferring a filing that names another company in the set, then
a material agreement, then the newest.

The build on 2026-12-13 produced 15 filings (3 10-Ks, 12 8-Ks) and 472 chunks,
about 285,000 estimated tokens. In that build none of the chosen 8-Ks named
another company in the set; the three 10-Ks each named the other two, in their
competitor lists.

## The boilerplate filter

Stage 03 keeps a chunk only when it holds something to extract. Six rules, first
match wins, each recorded per chunk with its reason:

| rule | what it matches |
| --- | --- |
| table of contents | a chunk whose words mostly sit on dotted leaders, page numbers or the words "table of contents" |
| exhibit index | the Item 15 exhibits and schedules section, or a table of exhibit numbers and descriptions |
| signature page | a short chunk whose content is the signature block |
| forward-looking statements | the safe-harbor paragraph, when it states no figures of its own |
| cover page | the commission's address block or the file number |
| page furniture | a heading with nothing under it, such as an item marked "Not Applicable" |

The share is measured in words, not lines, so a real paragraph printed beside a
page number is never dropped. On the 2026-12-13 corpus the filter dropped 77 of
472 chunks and about 40,000 of 285,000 estimated tokens, mostly the exhibits
section. `filter_report.json` lists every dropped chunk with its reason, and the
empty rate in stage 08 shows what the filter missed.

## Closed entity and relationship types

The model cannot invent a type. `entity_type` and `relationship_type` are Literal
enums in the JSON schema sent with every request and in the local Pydantic
contract, both built from `configs/ontology.json`, so an answer carrying "Firm"
or "SUPPLIES" fails validation instead of becoming a node. The run report proves
it in `type_closure`: the closed set it actually sent, whether it matches the
ontology, and how many attempts were rejected for a type outside it.

`pipeline/types_closed.py` is the second line of defence, applied in stage 05: a
near-miss label ("firm", "organisation", "sector", "competes with") is mapped onto
the canonical label, every mapping is recorded with its chunk, and a label with
no canonical match ("person", "individual") is refused so the record is held back
from the graph. `verification_report.json` reports the mapping count per run and
lists each mapping it made.

## Extraction, and the metadata on every record

Stage 04 sends the provider chain in the configured order, Gemini then OpenRouter
then Groq, free-tier ids only (`allow_paid: false` in `configs/backend.yaml`, and
the runner's preflight rejects a paid OpenRouter model).

Every record in `records.jsonl` carries the trace: company and company name,
filing type, fiscal period, section, source chunk id, provider, requested model,
served model, input tokens, output tokens, latency, the run id, the cache key and
an extraction timestamp. Stage 07 copies the filing and run fields onto every
edge, so a node or an edge can be traced back to its sentence and its run.

The timestamp is the moment this run's results were read back from the cache, not
the millisecond of each request: the tested runner does not stamp each call, and
this pipeline does not edit it. That makes `extracted_at` accurate to the run.

## The cache

The key names three things: the chunk text, the prompt version and the model ids.
`pipeline/cache.py` computes the SHA-256 of those three, and the prefix the
runner keys everything under carries the prompt version and a fingerprint of the
whole provider chain. Change the prompt or the model and the prefix changes, so
an old answer cannot be read back as if it were current.

Redis is the first choice. When it is unreachable, `FileStore` answers the same
calls and appends every saved result to `data/clean_pipeline/cache/local-cache.jsonl`,
so the run finishes and a later run reuses those answers. Hits and misses are
reported for every run.

## Verification

Stage 05 checks each extraction against its own source, and counts failures by
reason:

1. the evidence quote appears verbatim in the chunk
2. every entity name appears in its own evidence
3. every relationship endpoint exists in that chunk's entity list
4. no required string is empty
5. confidence is a number between 0 and 1
6. the source chunk id matches the chunk

Four of the six are also enforced by the tested contract during extraction, so
they can trigger the one repair attempt there. The name-in-evidence check runs
here, after the fact, because wiring it into the runner would mean editing that
tested file; a record that fails stays in the file with its reasons and is not
passed to the graph stages.

## The prompt

Stage 04 sends the prompt the tested backend already sends:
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
- its worked examples add prompt tokens to every request, which matters on a free
  tier with a small per-minute token cap.

Using it in stage 04 means changing `backend_runner.py` to accept a prompt
builder. That file is tested and this pipeline was told not to edit it, so the
choice stays open rather than being made silently.

## No dependence on older results

- The cache prefix is derived from `cleanpipe`, the prompt version and the model
  chain. Every Redis key this pipeline owns (cache, locks, counters, daily caps,
  dead-letter queue) sits under that prefix.
- `labels_path` is forced to `None`, so no older label file is read.
- Output goes only to `data/clean_pipeline/` and `reports/clean_pipeline/`.

## What each run reports

Stage 04 writes `run_report.json` next to the run folder. The things the pipeline
has to make visible are all in it:

**Schema errors.** Every rejected answer is counted by reason, with the chunk id
kept in the run folder's `raw-failures.jsonl`. The reasons are re-derived offline
from the saved raw answer, so no extra request is spent. The report carries
`attempts`, `failed_attempts`, `schema_error_attempts`, `schema_error_rate`,
`chunks_with_a_schema_error`, `chunks_repaired_after_one_retry`, `repair_rate`,
`chunk_ids` and `by_problem`. The repair attempt is the tested one: the same
prompt plus the validation message, once per provider.

**Tokens.** `by_provider` gives input and output separately, per provider, with
the average per call. `by_stage` says which stage spends tokens (only 04 does)
and that the other seven spend none. `per_chunk_average` is the number a bigger
corpus is priced from. Provider counts are cumulative under the cache prefix, so
a resumed run reports the whole corpus; `this_run` gives this sitting's requests
and cache reuse.

**Rate limits.** `rate_limits.by_provider` counts waits and total seconds each
provider spent inside its own RPM or TPM window, and `total_wait_seconds` adds
them up. A daily cap is a stop with a reason in `stopped_early`, not a failed
chunk, and `daily_cap_hits` lists where it happened.

**Cache.** `cache.hits`, `cache.misses`, the prefix and the key basis.

**Evals.** Stage 08 writes per-field precision and recall, quote containment, the
empty rate, the schema error rate, the verification counts and the filter's
saving to `eval_report.json`, and the same numbers as a markdown table in
`eval_report.md` for a README. Without a labels file the precision and recall
stay "Not measured" instead of turning into a made-up number.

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

Stage 07 always writes the graph document: one node per proposed entity, one edge
per extracted relationship, each edge keeping its chunk id, its verbatim evidence
and the filing and run it came from. That file is what a person reviews.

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
data/clean_pipeline/corpus_manifest.json      what was chosen and why (fetch path)
data/clean_pipeline/selection_manifest.json   what was selected and what each filter removed
data/clean_pipeline/chunks/chunks.jsonl       one chunk per line
data/clean_pipeline/chunks/chunks_kept.jsonl  what the filter kept
data/clean_pipeline/chunks/filter_report.json
data/clean_pipeline/cache/local-cache.jsonl   used only when Redis is absent
data/clean_pipeline/extraction/records.jsonl  every saved result, accepted or empty
data/clean_pipeline/extraction/verified.jsonl records with the verification block
data/clean_pipeline/extraction/run_report.json
data/clean_pipeline/extraction/smoke_report.json    the smoke run's verdict
data/clean_pipeline/graph/                    entities, nodes, edges, plan
data/clean_pipeline/embeddings/               vectors.jsonl and vectors_meta.json
reports/clean_pipeline/extraction/backend-<id>/  the runner's own run folder
reports/clean_pipeline/eval_report.json|.md
reports/clean_pipeline/ask_report.json
reports/clean_pipeline/compare_report.json|.md
```

`data/` and `reports/*/` are already in `.gitignore`.

## The graph-versus-vector comparison

Two stages answer the same question twice over the same corpus with the same
model, changing only the retrieval. Stage 09 answers one question both ways and
prints each answer with the evidence lines it used; stage 10 runs the question
file through both and scores the result.

**The graph path.** It matches the question's words against node names and
aliases as whole words, so "AMD" does not match inside another word. From the
matched nodes it walks the edges breadth-first for at most two hops, keeping the
hop each edge was found at. The evidence it may answer from is the cited
sentence of each matched entity and of each walked edge, taken from the records
that carry the citation; nothing is generated. Those sentences are numbered
`<chunk id>#E<n>` and handed to the model, which must answer from them and name
the ids it used. If no node name appears in the question, the path says so; if
`nodes.json` or `edges.json` is missing it says it has no graph and prints the
command that builds one. It never returns a silent empty answer.

**The vector path.** It embeds the kept chunks once and caches the vectors in
`data/clean_pipeline/embeddings/`, beside the chunk text hash and the embedder
name. A second run reuses them; an edited chunk is embedded again. The question
is embedded with the same model, the top k chunks come back by cosine
similarity, and each whole chunk is one numbered evidence line
(`<chunk id>#chunk`).

**What is held equal.** One prompt template, one configured model, one k, one
temperature. `k` caps how many evidence lines each path may hand the model, and
the graph path stops at the same number. A graph line is one cited sentence and
a vector line is one whole chunk, so the paths get the same number of lines, not
the same amount of text; the report says so rather than implying the two are
equal.

**Temperature.** It is sent explicitly, `0` by default from `pipeline/ask.json`,
on both paths, so a re-run cannot differ for a reason that has nothing to do
with the graph. It is recorded in `ask_report.json` and in `compare_report.json`
beside the model and the embedder. If a provider rejects it, the call is not
retried without it: the rejection is kept on that answer, counted per model, and
named in one line in both reports. That line says "accepted", not "honoured",
because acceptance means the provider returned an answer with the value in the
request, and no provider here reports the temperature it actually applied.

**The rule the experiment rests on.** An answer counts as correct only when the
expected answer appears in the text of the evidence lines it cites, and the
answer itself matches. A right answer with the wrong citation scores zero. A
citation id that was never offered to the model is reported as an unknown
citation. This is enforced in `score_path()` in stage 10 and tested directly,
including the case that matters most: the right answer cited to a sentence that
does not contain it.

**Placeholders are not scored.** Every expected answer in `pipeline/questions.json`
still starts with REPLACE. A question like that is counted, printed and marked
`unscored`, so an unchecked answer can never look like a win. Replace them with
answers you checked against the filing before reading any total.

**What stage 10 reports.** Per question: which path was correct, or "wrong
citation", "no evidence", "no graph" or "error"; the winner; the hops asked and
used; and tokens and latency per path. In total: questions, scored, placeholders,
graph correct, vector correct, both, graph only, vector only, neither, mean hops,
tokens and seconds per path. `compare_report.json` holds the numbers,
`compare_report.md` the table for the README. The embedder name, its vector count
and the answer model are in both, so no comparison runs on an unnamed embedder.

**The embedding choice.** A small local sentence-transformers model
(`sentence-transformers/all-MiniLM-L6-v2`, about 90 MB, CPU only, 384
dimensions) because it needs no quota, no key and no network, and fits inside
4 GB. It is the same family the naive RAG baseline used. The fallback, when the
package or the model is missing, is Gemini's free embedding endpoint; its model
id lives in `pipeline/ask.json` under `embedding.gemini_fallback_model` and is
read from there, never guessed. While that field is empty and the local model is
unavailable, stage 09 stops and says exactly which line to fill.

**The answer model** is the first provider in `configs/backend.yaml`, so one
configured id serves both paths and no id is invented here. The call goes
through `app/extraction/providers.py`, the tested transport the extraction
already uses, with a small JSON schema asking for `answer`, `evidence_ids` and
`insufficient_evidence`. That client now takes an optional `temperature` and
puts it in each provider's own request body; the extraction stages pass none, so
their behaviour is unchanged.

**What a graph win on ten examples proves, and does not.** A win shows the
wiring: that entity matching, the two-hop walk and the citation collection find
evidence for those questions, and that the answer built from those sentences is
the expected one. It does not show the graph is better than vectors in general.
The question set is ten hand-written examples, each scored on one expected
answer, and the corpus is three companies. A graph-only win on questions that
name two companies is close to what the graph was built to do, which is the
point of the test but also why it is not a benchmark. What would make it one:
more questions, several expected answers per question, questions written by
someone who has not seen the graph, and the same run repeated on a second
corpus.

## What is proven, and what is not

Proven here on 2026-12-13: stage 01 and stage 02 ran against live SEC EDGAR and
produced the 15-filing, 472-chunk corpus described above; stage 03 was run on
those chunks and its drops were read one by one; stages 04 to 08 are covered by
offline tests with fake providers and an in-memory cache, including one
end-to-end test that runs 03 to 08 in sequence; stages 09 and 10 are covered by
offline tests over a three-chunk fixture graph with a fake embedder and a fake
answerer, including the citation rule, the vector cache, the placeholder case
and the missing-graph case; stage 01b is covered by offline tests over a
fixture chunks file, including the form filter, a chunk with no form field, the
ticker and year filters composing, the cap running after them, the source file
staying untouched, a duplicate id stopping the run, and the written rows holding
every field stage 03 reads; the whole repository suite passes (769 passed, 1
skipped).

Stage 01b was run here on a 911-row chunks file written by the fetched corpus,
which has the same shape as her older file: it kept 911 of 911 for the form
filter, and with --tickers MSFT,NVDA --years 2026 it kept 276, which stage 03
then filtered to 224. Her own data/chunks/chunks.jsonl is not in the repository,
so those runs prove the stage, not her file's contents.

Not proven for 09 and 10: no live answer call and no live embedding call was
made from here, so her provider key, the free-tier limits on an answer call, the
Gemini embedding endpoint and the real vectors are all unverified. The local
embedding model is not installed here, so only its absence path was exercised.
Whether her configured model accepts `temperature: 0` is likewise unproven until
the first real call: the client puts the value in the request, and the report
will say per model whether the provider took it.

Not proven here, and to check on the laptop: Redis or Memurai actually running;
her real provider keys and free-tier limits; whether a free model returns a valid
answer at all (no live call was made from this side); Windows paths; and how long
a real 395-chunk run takes at her caps.

## Style

Plain functions with type hints, guard clauses instead of nesting, one-line
comments that say why, no lambdas, no inheritance, no banner comments, no file
over about 600 lines. A reader should be able to follow a stage from the top down
without jumping into `app/`.
