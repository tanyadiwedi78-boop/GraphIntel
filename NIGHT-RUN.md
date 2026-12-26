# Tonight: one clean 20-chunk run, and the number it produces

Twenty chunks, extracted by the real providers, nothing reused from any earlier run, then
a sheet you fill in and a scorer that turns your answers into precision, recall and
evidence accuracy.

The number is the point. Everything below exists to make it clean and to make it real.

---

## 1. Before the run (five minutes)

**Keys.** `app/extraction/02_extract.py` now reads `.env` itself, so the three keys only
have to be in the file, not exported in the shell:

    GEMINI_API_KEY=...
    OPENROUTER_API_KEY=...
    GROQ_API_KEY=...

Only the first is needed if Gemini answers; the other two are the fallback chain.

**The gate.** In `configs/backend.yaml`, `live_authorized: false` becomes `true`. That is
the only edit; it is the switch that lets anything be called.

**The selection.** The run draws its 20 chunks from the 1,887 you selected:

    dir data\extraction_phase\chunks.jsonl

If that file is missing, make it again first (it reads `data/chunks/chunks.jsonl` and
writes nothing else):

    python app/extraction/01_select_chunks.py --sections "1,1A,7" --max-chunks 2000

**A one-chunk smoke run.** It costs one call and about a minute, and it proves the key,
the model id and the schema before you spend the evening on twenty:

    python app/extraction/02_extract.py --out-dir data/runs/smoke --sample 1 --concurrency 1 --no-cache

What you want to see: `records written 1` and `run folder data/runs/smoke`. What you do
not want to see: `provider key missing`, `request_error`, or a `404` on the model. If the
smoke run writes no record, stop and send me that output; nothing below will work.

---

## 2. The run

    python app/extraction/02_extract.py --out-dir data/runs/2026-12-26-night --sample 20 --concurrency 4 --no-cache

It prints the twenty chunks first, one line each (ticker, item, chunk id), so you can see
what will be called before anything is called. Then it runs.

- **Where the files go.** Everything this run writes lands in `data/runs/2026-12-26-night`:
  `chunks.jsonl` (the twenty, with the text that was sent), `records.jsonl`, `trace.jsonl`,
  `run_state.json`. No older record is read, appended to or overwritten, and the shared
  `data/extraction_phase/records.jsonl` is not touched at all.
- **The cache is off.** `--no-cache` means no stored answer is read and none is written,
  so every one of the twenty is a real call tonight. The old cache file is left alone.
- **How long.** Twenty chunks at Gemini's five requests a minute is about four minutes of
  pacing plus the model's own time, so expect five to fifteen minutes. It is not stuck
  when it looks slow; the run prints a per-minute wait count when it is being paced.
- **If it stops**, run the same command again. Chunks already recorded are skipped, and
  nothing is called twice. Do not delete the folder unless you mean to start over.

What a good ending looks like:

    records written                 20
    chunks never extracted           0
    reconciliation                  0 skipped + 20 recorded + 0 never = 20 of 20

---

## 3. The numbers the run prints

    python app/extraction/03_report.py --out-dir data/runs/2026-12-26-night

Prints, for the run:

| number | where it comes from |
| --- | --- |
| p50 / p95 / average latency | the trace, per provider, over the calls it answered |
| input / output tokens | what the providers reported |
| tokens per second | output tokens over the time spent answering |
| valid JSON % | answers that parsed, over calls attempted |
| schema validation % | answers that passed the schema and the evidence rule, over calls attempted |
| entities / relationships per chunk | records written this run only |
| requests per 1,000 chunks | this run's requests projected to 1,000 |
| cost per 1,000 chunks | $0.00 on the free tier; the paid equivalent is step 08 |

The cost figure is the one number that comes from another step, because it is a price
table and not a measurement:

    python app/extraction/08_budget.py --out-dir data/runs/2026-12-26-night --chunks 1000

That prints the same run's tokens, requests and wall clock per chunk, and the paid
equivalent for 1,000 chunks at the published prices.

Also written into the run folder: `report.md` and `report.json`, the same numbers as a
page and as data.

---

## 4. The sheet you fill in (about twenty minutes)

    python evals/review_sheet.py --chunks data/runs/2026-12-26-night/chunks.jsonl --records data/runs/2026-12-26-night/records.jsonl --out evals/night/review-items.csv --text-out evals/night/review-chunks.txt --count 20

Two files:

- `evals/night/review-items.csv` — one row per decision. Open it in Excel.
- `evals/night/review-chunks.txt` — the text of all twenty chunks, in the same order, so
  you can read a chunk without hunting for it.

How many rows: every record carries the model's entities (up to eight) plus the
registrant, and up to twelve relationships, so twenty chunks land somewhere between 100
and 180 decisions, plus 40 `add-` rows for anything it missed (leave those empty when
nothing was missed). If that is too much for one sitting, do the relationships and their
quotes first, then as many entities as you have time for; the scorer reports what rests
on how much.

Fill in two columns and nothing else:

- **verdict** — `correct` or `wrong`, on entity and relationship rows. On an `add-` row,
  type the entity or the `source -> target` you expected, and leave the verdict as
  `missing`.
- **evidence_verdict** — `yes` or `no`, on relationship rows only. Does the quote in the
  `evidence` column support that relationship? A quote can be word for word in the chunk
  and still be attached to the wrong claim; only you can see that, and it is what this
  column measures.

**A blank row is never counted as correct.** It is counted as not reviewed and dropped
from the arithmetic, so if you run out of time, leave the rest blank rather than guessing.

---

## 5. The number

    python evals/score_review.py --sheet evals/night/review-items.csv

It prints the counts behind every figure:

    entities        correct 41, wrong 7, missing 4, unreviewed 0
      precision     41/48 = 0.854
      recall        41/45 = 0.911
      f1            0.882
    relationships   correct 12, wrong 5, missing 3, unreviewed 0
      precision     12/17 = 0.706
      recall        12/15 = 0.800
      f1            0.750
    evidence quotes supported 11, not supported 4, unreviewed 0
      evidence-quote accuracy  11/15 = 0.733

(the numbers above are a shape, not a result)

- **Entity precision** — of the entities it produced, how many you called right.
- **Entity recall** — of the entities that were really in those chunks, how many it found.
- **Relationship precision and recall** — the same for relationships.
- **Evidence-quote accuracy** — of the quotes you judged, how many actually support the
  claim they were attached to. This is the one a substring check cannot give you.

Twenty chunks is a small sample, and the report says so. What it does give you is a real
measurement of this pipeline on your data, with your judgement behind every number.

---

## What changed in the code for this

| file | change |
| --- | --- |
| `app/extraction/02_extract.py` | `--out-dir` (every file the run writes stays in that folder), `--sample N` (a spread of chunks, one call and one record each, deterministic), `.env` is read, and the run prints its folder and its sample |
| `app/extraction/extract_run.py` | every record carries `run_id` and `prompt_version` in its metadata; a rejected answer is no longer written to the cache when the cache is off |
| `app/extraction/extract_prompts.py`, `extract_client.py` | the schema sent to Gemini has `additionalProperties` and `maxItems` removed at every depth, because Gemini's responseSchema refuses them (400 "Unknown name additionalProperties"); the reply is still judged against the full schema, so nothing we enforce got weaker |
| `app/extraction/03_report.py` | `--out-dir`; a cost-per-1,000-chunks line; a crash in the printed report whenever the cache was bypassed is fixed |
| `app/extraction/08_budget.py` | `--out-dir` |
| `evals/review_sheet.py` | an `evidence` column with the full quote and an `evidence_verdict` column |
| `evals/score_review.py` | evidence-quote accuracy, with blanks never counted |
| `tests/test_night_run.py` | fifteen offline tests: the sample is deterministic and spread, a clean run writes only in its own folder, a second run asks nothing again, every record carries its run id, the env file is read without python-dotenv, a provider with nothing to send is not probed, the sheet carries the quote, and the scorer's evidence arithmetic |

Nothing in `data/` or `evals/` was changed, and the extraction prompt was not touched.

---

## What is still not built, so it cannot be claimed tonight

- The graph write (`05_write_graph.py --write`) needs a running Neo4j, and has never been
  run against one.
- Neither answer path (`06_agent.py`, `11_answer_question.py`) has run against a live
  model, so there is no answer accuracy, no latency and no cost per question yet.
- Entity resolution quality (`04_resolve.py`) has a pairs sheet that has never been filled.
- Semantic caching on extraction is deliberately not built: a cached answer's evidence
  quote is not in the chunk it would be reused for, which breaks the citation rule.
