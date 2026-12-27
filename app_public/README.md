# The live demo: ask a question, get quoted evidence

This folder is a small web app over a committed slice of the corpus. A visitor types a
question about a company's 10-K, and the page answers by quoting the filing passages that
match, each with the chunk id it came from. Nothing in it needs a paid API, an account or
a laptop left running.

Run it locally:

    pip install -r app_public/requirements.txt
    streamlit run app_public/streamlit_app.py

## What one question does

1. The question is embedded with `sentence-transformers/all-MiniLM-L6-v2`, the same small
   model that embedded the chunks.
2. The fifty nearest chunks by cosine are scored again on the question's own words, and a
   rare word counts for more than a common one.
3. The best five chunks are shown as evidence, with company, form, filing date, item,
   accession and chunk id.
4. The passages that cover enough of the question are quoted, at most one per chunk, and
   each quote carries the number of the evidence row it came from.
5. Below a fixed score the app refuses instead of quoting something unrelated.

The answer is quoted, not written. No model composes a sentence, so the page cannot
invent one; the cost of that choice is that a multi-hop question gets evidence rather than
a joined-up answer.

## The corpus that is committed

Built once by `scripts/build_public_corpus.py` from SEC EDGAR, then committed so the page
has no runtime download:

| company | form | filed | chunks |
| --- | --- | --- | --- |
| NVIDIA | 10-K | 2026-02-25 | 140 |
| Microsoft | 10-K | 2026-07-29 | 125 |
| Alphabet | 10-K | 2026-02-05 | 139 |
| Amazon | 10-K | 2026-02-06 | 123 |
| Meta Platforms | 10-K | 2026-01-29 | 205 |
| Apple | 10-K | 2022-10-28 | 96 |
| Tesla | 10-K | 2026-01-29 | 167 |
| Advanced Micro Devices | 10-K | 2026-02-04 | 170 |
| Intel | 10-K | 2026-01-23 | 214 |
| Oracle | 10-K | 2026-06-22 | 178 |

Ten filings, 1,557 chunks, about 953,000 estimated tokens. Apple is the FY2022 10-K on
purpose: the twenty-question set in `app/extraction/questions.json` was hand-checked
against that filing, so it is the one the numbers below can be measured on.

Intel is chunked as one whole document, which is the honest outcome for that filing. Its
10-K writes the body as prose with no Item headings and lists the items once in a
cross-reference index on its last pages, so a heading-based split would put every section
inside the final percent of the text and drop the rest. `detect_sections` now refuses a
split whose first heading lands past a quarter of the text, and the filing falls back to a
single document: 214 chunks instead of the 2 it produced before.

## Numbers, measured not targeted

`python scripts/measure_public_demo.py` writes `app_public/corpus/measurements.json`.
These are the numbers from that run on 27 December 2026, on one CPU core:

| what | value | how it was measured |
| --- | --- | --- |
| evidence phrase in the top-1 chunk | 7 of 20 | the twenty-question set, phrase searched in the retrieved chunk text |
| evidence phrase in the top-5 chunks | 11 of 20 | same |
| evidence phrase inside the quoted answer | 5 of 20 | same, against the quotes the answer actually carries |
| expected evidence present in the corpus at all | 18 of 18 | every phrase that the question set carries |
| real questions refused | 2 of 20 | the app's own refusal threshold |
| off-topic questions refused | 8 of 8 | a fixed set of questions the corpus cannot answer |
| retrieval and quoting latency | 11.8 ms p50, 14.6 ms p95 | warm model, one question at a time; a repeat run gave 12.2 ms and 14.2 ms |
| cold start | about 4 s | loading the sentence model before the first question |

Not measured, and not to be claimed anywhere:

- Answer accuracy. No model writes the answer, so there is no generated answer to score.
- Latency on the host that serves the page. The numbers above are from the build machine.
- Anything about the graph path. It is not in this demo.

The honest reading of 11 of 20: retrieval finds the right filing and section often, and
the exact passage less often. Two things moved this number. The rerank lifted it from 8 to
13 on the nine-filing corpus. Adding Intel, which is the largest filing at 214 chunks,
then took it back down to 11: more chunks from one long document compete with the right
Apple chunk for the same top five. Both numbers are real, and the current corpus is the
one measured here. A stronger embedding model or smaller chunks would likely lift it
again; neither has been tried.

## Deploy it (Streamlit Community Cloud, free)

1. Push this branch and merge it, or deploy from the branch directly.
2. Go to share.streamlit.io, sign in with GitHub, and choose **New app**.
3. Repository `tanyadiwedi78-boop/GraphIntel`, branch `main`, main file path
   `app_public/streamlit_app.py`.
4. Deploy. The first build installs `app_public/requirements.txt` and takes a few minutes
   because it installs torch.

Streamlit's own documentation says it takes the dependency file from the directory of the
entrypoint file first and only then from the root of the repository ("Community Cloud will
use the first dependency file it finds. Community Cloud will search the directory where
your entrypoint file is, then it will search the root of your repository",
docs.streamlit.io, deploy your app, app dependencies). That is why this folder carries its
own `requirements.txt`: the root one lists the whole project, including Neo4j, Postgres and
the test tools, and it is never installed for this app.

No secrets are needed: there is no API key anywhere in this folder. If the free tier runs
out of memory on the torch install, the same folder runs unchanged on a Hugging Face Space
with the Streamlit SDK.

## How the folder is laid out

One folder per job, the same split the rest of the project uses:

| folder | what lives there |
| --- | --- |
| `streamlit_app.py` | the page, and only the page: it draws, it does not decide |
| `corpus/` | the committed chunks, their vectors, the manifest, and the one module that reads them |
| `retrieval/` | embedding the question, searching, and the quoted answer, because the answer only quotes what retrieval found |
| `graph/` | empty until the graph data is committed; its README says exactly what will go there and which stage produces it |
| `extraction/` | a README only, pointing at `app/extraction/` so nobody wonders why there are two |
| `config.py` | the settings both folders share: paths, top-k, the refusal threshold, the example questions |

Nothing under `app_public/` imports `app/extraction`, and `app/extraction` is untouched: her
numbered pipeline stays exactly where it is.

## Files

| file | what it does |
| --- | --- |
| `streamlit_app.py` | the page: question box, answer, evidence, timings |
| `config.py` | every setting: paths, top-k, the refusal threshold, example questions |
| `requirements.txt` | what the page needs installed |
| `corpus/store.py` | reads the chunks, the vectors and the manifest |
| `corpus/chunks.jsonl` | the committed chunks, one JSON object per line |
| `corpus/vectors.npy` | one float32 vector per chunk, in the same order |
| `corpus/manifest.json` | the filings that went in, their SEC URLs and the build settings |
| `corpus/measurements.json` | the measured numbers above, written by the measuring script |
| `retrieval/embedder.py` | loads the sentence model once and embeds a question |
| `retrieval/text.py` | the words a question is really about, once the filler is dropped |
| `retrieval/search.py` | cosine search over the committed vectors, then the word-overlap rerank |
| `retrieval/answer.py` | cuts chunks into passages, picks the ones that cover the question, builds the citations |
| `retrieval/ask.py` | one question end to end: search, quote, and time both |
| `graph/README.md` | what the graph answer will need, and where it comes from |
| `extraction/README.md` | why the extraction stages are not in this folder |
