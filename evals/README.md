# Evals: whether the extraction is right, not just how much it produced

Two files and two commands. Nothing here calls a model, and nothing here writes to the
pipeline's data.

## 1. Write the labelling file

    python evals/make_labels.py

It reads the selected corpus (`data/extraction_phase/chunks.jsonl`), picks fifteen real
chunks, and writes `evals/labels-15.jsonl`. The pick is deterministic: the same corpus
always gives the same fifteen chunks in the same order, so a score taken today is
comparable with one taken next month. It is stratified: every filing type and section in
the corpus is represented before any of them gets a second chunk. It skips chunks that
cannot state a relationship, which are the short ones and the boilerplate ones the
pipeline already answers with an empty record without a call.

It will not overwrite a labels file that already exists, because that file may hold work
you typed. If you really mean to start over, `--force` overwrites it.

## 2. Fill it in

One JSON object per line. Each line has the chunk's metadata, the chunk's text, and two
empty lists. You only type facts into the two lists; leave `metadata` and `text` alone.

An entity, as it appears in the text:

    {"canonical_id": "", "canonical_name": "Acme Corp", "type": "ORGANIZATION", "aliases": []}

A relationship between two entities you have already listed:

    {"source": "acme_corp", "target": "widget_labs", "type": "DEPENDS_ON"}

Rules that make the score mean something:

- **Type only what the chunk states.** If the chunk names one company and states nothing
  about it, list the entity and no relationships. An empty pair of lists is a real answer.
- **`canonical_id` may be left blank.** The scorer slugs the name for you, which is the
  same normalisation the pipeline enforces (lower case, underscores). If you type an id,
  it is slugged the same way, so `ACME CORP` and `acme_corp` are the same entity.
- **`type` uses the pipeline's vocabulary** in `app/extraction/vocabulary.json`, so a
  score can be split by type. A blank type still counts as an entity, under
  `unlabelled_type`.
- **Leave a template row blank** rather than deleting it; blank rows are ignored.
- **Do not label a chunk you cannot read.** Leave its lists empty and it is skipped, and
  the run says how many were skipped.

## 3. Score

    python evals/score.py

It reads `evals/labels-15.jsonl` and `data/extraction_phase/records.jsonl` and prints:

- entity and relationship **precision** and **recall**, with labelled, extracted, matched,
  missing and extra counts;
- the same split **by entity type and by relationship type**;
- how many labelled chunks have no record yet (everything in those counts as missed);
- the first few missing and extra ids, so the misses are inspectable.

`--show 20` lists more misses. `--json` prints the numbers instead of the table.

Matching is exact on the normalised `canonical_id`, and a relationship matches only when
the pair and the type all match. No substring and no partial name ever counts, so
"Acme" and "Acme Corp" are two different entities unless the labels say otherwise. A tail
record (`<chunk>#tail`) carries its own chunk id and is not scored against the head chunk.

If the labels are still empty it prints "nothing to score yet" and stops, rather than
dividing by zero.

## The verdict sheets, which are quicker to fill in

The labelling file above asks you to type the truth for a chunk. The verdict sheets ask a
smaller question about what the pipeline already produced: was this item right. Both
measure the same thing; the sheets take less of your evening.

    python evals/review_sheet.py     # writes evals/review-items.csv and evals/review-chunks.txt
    python evals/score_review.py     # entity and relationship precision, recall and F1

`review-items.csv` has one row per entity and per relationship the run produced, with a
blank `verdict` column: put `correct` or `wrong` in it. At the end of each chunk there is
an `add-entity` and an `add-relationship` row for anything the extractor missed: fill in
the item and leave the verdict as `missing`. Blank rows are not scored and never count as
wrong. The instructions are the `#` lines at the top of the file, and `review-chunks.txt`
holds the text of every chunk in the same order, because a 4,000 character cell is
unreadable in a spreadsheet. `score_review.py` prints the counts behind every number.

One command for a whole run, which writes that sheet and scores it:

    python app/extraction/accuracy.py --run data/runs/2026-12-26-night --make-labels
    python app/extraction/accuracy.py --run data/runs/2026-12-26-night

It writes `labels.csv` inside the run folder in the format above, with one added
`type_verdict` column, and scores it with `score_review.py`'s functions rather than a
second copy of them. With no labels file it prints the counts alone and says so.

    python evals/make_merge_pairs.py # writes evals/merge-pairs.csv from step 04's pairs
    python evals/sweep_threshold.py  # precision and recall at every threshold

`merge-pairs.csv` asks one question per row: are these two names the same entity. Answer
`same` or `different`. Half the thirty pairs sit near the 0.85 cut, where the answer
moves the threshold, and half are obvious, which is how you catch a sheet you are filling
in carelessly. The sweep re-decides every pair at each cut and names the lowest cut that
makes no wrong merge, which is the one to use: a wrong merge puts two companies in one
node, while a missed merge only leaves two nodes for one company. Step 04 writes the pairs
file (`reports/extraction_phase/resolution-pairs.jsonl`) on every resolve run.

Both sheets refuse to overwrite a file that already exists, because it may hold your
verdicts; `--force` starts over and loses them.
