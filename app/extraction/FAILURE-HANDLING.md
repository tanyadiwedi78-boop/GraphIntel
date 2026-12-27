# Failure handling, as design

This page is about what happens when a provider pushes back. It is written as design, not as a list of code details, because the behaviour is the point: a run must spend its free allowance on answers, not on failures, and it must stop cleanly when the provider is refusing every call.

The code lives in `02_extract.py`, `extract_run.py` and `extract_answers.py`. Every number a run prints about this comes from its own `run_state.json` and `report.md`, so the page describes the mechanism and the report holds the figures.

## Pacing and the daily cap

Every provider has a request rate and a daily request cap in `configs/backend.yaml`. The pacer holds calls to the rate, and it counts tokens as well as requests, so a long chunk cannot quietly spend a minute's token allowance on its own.

The daily cap is counted in attempts, not in answers. Each request that leaves the machine increments the counter before the answer comes back, so a 503, a 429, a retry and a probe all count exactly like a successful call. That is the honest model, because the provider counts them the same way.

The consequence is worth stating plainly: on a 500 a day free tier, the allowance buys 500 requests, not 500 records. A chunk that fails three times costs four of them.

## Retries, and why the wait grows

Two kinds of failure are retried, and they are treated differently on purpose.

A 429 is a rate limit. A per-minute one clears in seconds, so the run slows the pacer down, waits, and tries again. A per-day one cannot clear until the provider's day turns over, so the provider stops instead of burning attempts against a wall.

A 5xx is the provider under load. It is not a broken request, so it earns its own budget: three retries for the same chunk. The wait between them grows with the retry, about 1 second, then 2, then 4, so a provider that is briefly shedding load gets time to recover rather than a burst of immediate repeats.

Every other answer is not retried. A 401 or a 402 stops the provider at once, because no retry can fix a key or a bill.

## The circuit breaker

The breaker stops a provider for the rest of the run. It exists so one bad night cannot spend a whole day's allowance.

What trips it:

- a 401 or a 402, because the provider will refuse every call the same way;
- nine 5xx answers in a row across chunks, because that is a provider refusing everything, not one unlucky chunk;
- a daily limit, which stops the provider until the quota resets;
- five per-minute limits in a row, which sets the provider aside for this run and lets the next provider take its chunks.

What does not trip it: a single 5xx, a schema failure, or an answer that fails a rule. Those are per-chunk problems, and each one is counted rather than escalated.

Nine is a deliberate number. One bad chunk can produce four 5xx answers on its own, one attempt and three retries, so a smaller threshold would stop a healthy run because of a single unlucky chunk.

When the breaker fires, the run says so on one line: which provider stopped, why, how many requests were spent, and that the chunks not yet sent were skipped. The remaining chunks are not attempted, and nothing is written for them.

## The cache and the idempotency key

Every chunk has a cache key built from its text, the prompt version, the model id and the schema version. Change any one of them and the key changes, so an answer produced by an older prompt can never be served as if it were current.

Two rules follow from that.

A call that failed at the transport is never cached. A 503 produces no answer, so there is nothing to store, and the chunk is simply unrecorded.

An answer that came back and failed a rule is cached as a rejection, with its reasons. That is deliberate: the same chunk with the same prompt and the same model will fail the same way, so re-sending it would spend another request to learn nothing. `--no-cache` ignores stored rejections for a run where the prompt has changed.

## Resumable runs

The records file is the checkpoint. Before a task is spawned, the run reads the chunk ids that already have a record and skips them.

That gives the rule that matters on a bad night: a chunk with no record is retried on the next run, and a chunk with a record is never sent again. A run that stopped at 120 of 1,890 chunks resumes at 121, not at 1.

## The numbers a run prints

Every run now carries a backpressure block, printed at the end when a run stopped early, written into `report.md` and `report.json`, and shown by `03_report.py` for any run folder, including one where no record was written.

It reports:

- requests made, split into answered, 503, 429 and other error;
- retries attempted, and the total time spent waiting between them;
- calls spent on chunks that never produced a record, which is the waste number;
- effective calls per accepted record, that is requests divided by records written;
- whether the breaker opened, at which chunk, and after how many requests.

On a healthy run those numbers are boring. On a bad night they are the whole story.

## Worked example: the night the provider answered 503 to everything

On 27 December 2026 the first full run was started on `gemini-3.5-flash-lite`. Every call came back 503, including every retry. Google's status page showed no incident, so this was free-tier capacity shedding rather than an outage.

The code at the time had no breaker for server failures. Each chunk was given one attempt and three retries, then counted as failed and the run moved to the next chunk. Because each attempt counts against the daily cap, one failing chunk cost four requests, and a 500 a day allowance therefore bought about 125 chunks' worth of pure failure. The rest of the corpus, roughly 1,760 chunks' worth of calls, was never sent. The run ended at the cap with no records.

Three things were wrong with that, and all three are now fixed:

1. A provider refusing every call had no way to stop the run. There is now a breaker at nine consecutive 5xx answers, which stops after about three chunks instead of 125.
2. The wait between 5xx retries was flat, because it used an index that never moved inside the retry loop. It now grows, about 1, 2 and 4 seconds.
3. The waste was invisible. The run now prints and saves the backpressure numbers above, so a stopped run says what the failure cost.

The numbers in this section are arithmetic from the cap and the retry budget. The figures from that specific run are in its own `report.md`; they are hers to quote, and the README table is filled from the report, not from this page.
