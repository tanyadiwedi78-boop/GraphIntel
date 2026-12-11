# The extraction eval set

A fixed set of chunks with a reviewed answer for each, so a run can be compared
with another run and the number means something.

## What "fixed" means

The set is one file of chunks, picked once by a rule and never re-picked. The
rule is round-robin across form, table flag and item id, in chunk id order
inside each group, so the set covers the real mix of the corpus instead of one
long section. The same chunks file always produces the same set, and the
manifest records a sha256 of the chosen chunk ids so a changed set is visible.

## Build it once

```
python scripts/make_labels.py --count 200 --chunks-out data/eval/eval_set.jsonl --out reports/labels-eval.json --manifest data/eval/manifest.json
```

That writes three things: the chunks to run, the labels template, and the
manifest. Every chunk in the template starts `reviewed: false` with empty
lists, so nothing is scored until you fill it in.

## Label it

For each chunk, put the correct answer in `entities` and `relationships`, then
set `reviewed: true`. Leave `source_hash` exactly as written: the scorer
refuses labels whose source hash does not match the chunk, because a label that
does not belong to the text would quietly score the wrong thing.

Chunks you leave unreviewed are excluded from precision and recall. They are
never counted as wrong, and they are never counted as right.

## Run the baseline

`live_authorized: true` in `configs/backend.yaml` first, then:

```
python scripts/run_backend_extraction.py --chunks-file data/eval/eval_set.jsonl --chunks 200 --labels reports/labels-eval.json --key-prefix eval_single
```

`--key-prefix eval_single` keeps this run's cache and stats away from the real
ones, so a later A/B cannot be confused by a cache hit from this run.

## The numbers, and what each one means

In `summary.json`, under `quality`:

| number | what it says |
| --- | --- |
| `entity_precision`, `entity_recall`, `entity_f1` | whole entities, name and type together |
| `entity_name_precision`, `entity_name_recall` | names alone, ignoring the type |
| `entity_type_accuracy` | of the names that matched, how many carried the right type |
| `relationship_precision`, `relationship_recall`, `relationship_f1` | whole relationships, endpoints and type together |
| `relationship_endpoint_precision`, `relationship_endpoint_recall` | the two endpoints alone, ignoring the type |
| `relationship_type_accuracy` | of the endpoint pairs that matched, how many carried the right type |
| `quote_containment_rate` | the quote is a substring of the chunk, nothing more |
| `coverage.reviewed_labels` | how many chunks the numbers rest on |

A low `entity_name_recall` means items were missed. A low
`entity_type_accuracy` with a high name recall means the right things were
found and typed wrongly. Those are different bugs and the table separates them.

## The section-line A/B

Same file, same chunks, one prompt line different, two separate caches:

```
python scripts/run_backend_extraction.py --chunks-file data/eval/eval_set.jsonl --chunks 200 --labels reports/labels-eval.json --section-aware false --key-prefix ab_off
python scripts/run_backend_extraction.py --chunks-file data/eval/eval_set.jsonl --chunks 200 --labels reports/labels-eval.json --section-aware true --key-prefix ab_on
```

Each summary records `section_aware` and `overrides`, so a report always says
which arm it was. Compare `entity_f1`, `entity_type_accuracy` and the empty
count between the two, and keep both summaries: one number without the other is
not a comparison.

## What this cannot tell you

These numbers are only as good as the labels. Unreviewed chunks are excluded,
so a set of 200 chunks with 40 reviewed is a 40-chunk result, not a 200-chunk
one. `coverage.reviewed_labels` is the size of the real sample.
