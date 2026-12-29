# The live link

One small web app that answers a question over the filings and shows the path that
answered it and the chunks behind it. It is built to run on a free CPU host, so it never
loads sentence-transformers, never reaches Neo4j and never reads a laptop's data folder.

This folder is the serving layer, not a second pipeline. It reads what the existing
stages already wrote.

## What it does

```
question
   |
   v
router.py     the graph, the passages, or both, from rules you can read and test
   |
   +--> engine.py   the passages: the nearest embedded chunks (or word matching)
   |                the graph: every edge within two hops of the entities named
   |
   +--> answer.py   one model call over labelled evidence, then a citation check:
                    every chunk id the model names must be one it was given
   |
   v
app.py        one answer, one badge, the citations under it
```

The router is the claim `architecture.md` makes in Phase 3, and the page shows the
decision instead of hiding it. A question that names two companies, or asks how two
things are related, goes to the graph. A question that asks what one filing says, or
for a figure, goes to the passages. One company with no clear signal runs both.

The citation check is step 11's, kept exactly: an answer that cites a chunk it was not
given is refused and the refusal is shown. When no key is set, or every provider fails,
the page quotes the filing's own sentence with its chunk id and says it was quoted
rather than written. A quoted sentence cannot be wrong about a fact it does not state.

## The bundle

`serve/bundle.py` writes one gzipped JSON file holding the chunk text, the vectors and
the graph. That file is the whole deployment: about 1.5 MB for 400 chunks with
`gemini-embedding-001` vectors.

| in the bundle | from | why |
| --- | --- | --- |
| chunk text, company, form, period, section | `data/extraction_phase/chunks.jsonl` | a citation has to show the sentence it came from |
| vectors | `data/extraction_phase/chunk_embeddings.json` (step 09) | the question is embedded with the same model, so no local model is needed |
| nodes and edges | step 04 and 05 (`entities.json`, `graph_edges.json`), or stage 06 and 07 (`graph/nodes.json`, `graph/edges.json`) | the graph path walks resolved entities, not strings |
| company names | `configs/companies.json` | a question that names one company searches only that company's filings |

What it deliberately leaves out: records, dead letters, labels, prompts, caches and
every file the Space would never open. An edge whose chunk is not in the bundle is
dropped, because its citation could not be shown.

## Run it here first

Windows PowerShell, from the repository root:

```
python app\extraction\09_embed_chunks.py      # once, if the vectors file is not there yet
python serve\bundle.py                        # writes serve\artifacts\bundle.json.gz
uvicorn serve.app:app --port 8000             # open http://127.0.0.1:8000
```

The second command prints what went in: chunks, how many have vectors, nodes, edges,
and anything dropped. A bundle with no vectors answers by word matching, and a bundle
with no graph sends every question to the passages; both say so on the page and in the
terminal.

The provider chain is read from `configs/backend.yaml`, so the page and the pipeline
cannot disagree about which model answered. With no key in the environment, the page
quotes the evidence instead of calling a model.

## Deploy it

```
python serve\build_space.py                   # writes dist\graphintel-space
$env:HF_TOKEN="hf_..."                        # a token with write access, from hf.co/settings/tokens
python serve\build_space.py --upload --repo-id <account>/graphintel
```

That creates the Space if it does not exist and uploads the folder. Then set the key in
the Space: Settings, Variables and secrets, `GEMINI_API_KEY` (and optionally
`OPENROUTER_API_KEY`, `GROQ_API_KEY`). Without a key the Space still answers, by quoting.

To check the exact files before uploading, the folder is `dist/graphintel-space`:

```
dist/graphintel-space/
  Dockerfile                 python:3.11-slim, one pip install, uvicorn on 7860
  requirements.txt           fastapi and uvicorn, nothing else
  README.md                  the Space card
  serve/app.py               the two routes and the page
  serve/engine.py            the bundle, the search and the graph walk
  serve/router.py            which path, and why
  serve/answer.py            the model call and the citation check
  serve/page/index.html      the page
  serve/chain.json           provider order and model ids, copied from configs/backend.yaml
  serve/artifacts/bundle.json.gz
```

## Routes

| route | returns |
| --- | --- |
| `GET /` | the page: one question box, one answer, its badge, its citations |
| `POST /ask` `{"question": "..."}` | path, route reason, answer, status, citations, counts, latency |
| `GET /healthz` | what the bundle holds, which keys are set, the answer chain |

`GET /?q=<question>` runs the question on load, so an answer can be linked to.

## Limits, stated rather than hidden

- **No Neo4j.** The graph path walks the resolved JSON in memory. A few hundred nodes
  need no database, and a Space has no business reaching one on 31 December. Neo4j
  stays a January addition, as `architecture.md` has it.
- **No XBRL and no filing tables.** A figure is quoted from the sentence that states it.
  A number the filings only give in a table will not be found. That is the next arm of
  the router, not this one.
- **Word matching is the fallback, not the method.** With no vectors the page compares
  words, which finds the right passage often enough to demo and not often enough to
  measure. Run step 09 and rebuild the bundle before quoting any accuracy number.
- **Twelve edges and 2000 characters per passage go to the answer model.** A walk from
  a hub can reach most of a small graph, and a free provider has a tokens-a-minute cap.
- **No conversation memory.** Each question is answered on its own; the page has no
  follow-up context.
- **No rate limiting and no logging beyond the terminal.** A public link should have
  both before it is shared widely.
- **The numbers in `architecture.md` Phase 5 are not in this folder.** The scored
  comparison is `pipeline/09_ask.py` and `pipeline/10_compare.py` plus the eval set,
  which is out of scope here.

## Tests

```
python -m pytest tests/test_serve.py
```

Twenty-one tests, offline: the bundle round trip, every routing rule, cosine ranking,
the graph walk, the citation check accepting and refusing, the quote fallback, the
provider chain falling through to the next provider, the two routes over a real request,
and the Space folder's contents. The provider call is a fake, so the citation rule is
tested without a key.
