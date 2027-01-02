# rag_arms

A measured RAG system over the 12,276 SEC chunks that already exist in this repo.
Nine retrieval arms, one answering step, one scored table, one page.

It reads two files and never writes to them: `data/chunks/chunks.jsonl` (the corpus) and
`rag_arms/data/qa/questions.jsonl` (92 questions with their gold evidence). It has its own
config, its own requirements and its own entry points. Nothing here imports from `app/`,
`pipeline/`, `evals/` or `configs/`, and nothing outside imports from here.

There is no chunking in this project. The chunks already exist. The only text shaping is
`split_into_windows` inside `corpus/index.py`, and it exists because the embedding model
reads about 256 tokens while a chunk can run to 800: a chunk is cut into overlapping
windows, embedded, and reported as one result.

## The answer key, and the caveat that travels with every number

`rag_arms/data/qa/questions.jsonl` holds 92 questions: 30 single hop, 30 two hop, 12 three
hop, 10 aggregation, 10 out of scope. Each row carries its gold chunk ids and the quoted
sentence the answer rests on.

The `expected_answer` strings were written by a model from those quoted sentences. No
human wrote them and no human has checked them. The quotes themselves can be checked
against the filings, and the gate checks that every quote an answer cites appears word for
word in a chunk that was actually retrieved, but the answer strings are not a reviewed
key. Treat every accepted number below as measured against a model-written key.

## The nine arms

| arm | what it does | model calls |
| --- | --- | --- |
| `closed_book` | answers from the model's memory, retrieves nothing. The control. | one answer call |
| `vector_top5` | dense search over the windows, five chunks | one embed per question, one answer call |
| `vector_top10` | the same search, ten chunks | one embed per question, one answer call |
| `word_only` | BM25 over the windows, no embedding at all | one answer call |
| `hybrid` | dense and word results fused by reciprocal rank | one embed per question, one answer call |
| `reranked` | search 50, a cross-encoder keeps 5 | one embed, one rerank, one answer call |
| `rewritten` | the model rewrites the question, then dense search | one rewrite call, one embed, one answer call |
| `table_lookup` | a parsed table row answers, quoted as it stands | none |
| `graph` | vector search, then the graph adds neighbour chunks | one embed per question, one answer call |

The table arm and the word arm's retrieval make no model call. The table arm answers from
the row itself, so it is free. The word arm still pays for the answer step, because a
passage has to become an answer somehow; what it never pays for is an embedding.

`table_lookup` reads `rag_arms/data/qa/table_rows.jsonl` and `graph` reads
`rag_arms/data/qa/graph_edges.jsonl`. Neither file exists yet. When they are absent the
table arm searches like the vector arm and the graph arm returns its vector results with no
neighbours, so neither can break a run.

## What each number means

- **retrieved**: at least one gold chunk id is in the retrieved list. This measures search,
  not answering.
- **grounded**: every citation points at a chunk that was actually retrieved and its quote
  appears in that chunk, word for word. The gate in `answering/answer.py` enforces this in
  code. A citation to a chunk that was not retrieved fails the row.
- **accepted**: grounded, not a refusal, and the expected answer appears in the answer or
  in one of its quotes. This is the headline number.
- **refusal correct**: on the 10 out-of-scope questions, the system refused. Shown as x/10.
  A refusal on one of the 82 in-scope questions is counted separately as a miss.
- **p50 and p95**: over questions, errors counted but left out of the percentile, for
  retrieval and for the answer step separately.
- **tokens and cost**: from `config.yaml` prices, or `unknown` when the model has no price
  there. A model with no price never reports zero.

The answer model is `gemini-3.1-flash-lite`, called directly on Gemini's OpenAI-compatible
endpoint with `GEMINI_API_KEY`, so the answer step is one code path whatever the provider.
The price in `config.yaml` is the published paid-tier rate read on 2 January 2027: $0.25 per
million input tokens and $1.50 per million output tokens. A free-tier key costs nothing, so
read the cost column as what those tokens would cost at paid rates, not as a bill.

`closed_book` cites nothing, so its grounded and accepted columns are 0 by construction.
That is the point of the control: it proves the gate is doing something.

Two runs are only comparable when their fingerprints match. Every `summary.json` records
the sha256, bytes and rows of both the corpus and the question file it ran against.

## The table

Not run yet. `config.yaml` holds the prices, so the cost column fills in when the first arm
runs. Replace this block with the output of `05_report.py` when there are real numbers.

| arm | questions | retrieved | grounded | accepted | refusal correct | refused in scope | retrieval p50 | retrieval p95 | answer p50 | answer p95 | tokens in | tokens out | cost | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| closed_book | not run | | | | | | | | | | | | | |
| vector_top5 | not run | | | | | | | | | | | | | |
| vector_top10 | not run | | | | | | | | | | | | | |
| word_only | not run | | | | | | | | | | | | | |
| hybrid | not run | | | | | | | | | | | | | |
| reranked | not run | | | | | | | | | | | | | |
| rewritten | not run | | | | | | | | | | | | | |
| table_lookup | not run | | | | | | | | | | | | | |
| graph | not run | | | | | | | | | | | | | |

The report also prints accepted per stratum, because the arms disagree by hop count: a
single-hop question is a search problem, a three-hop question is not.

## How to run it

From the repository root, in this order:

```
python -m pip install -r rag_arms/requirements.txt

export GEMINI_API_KEY=your-key             # PowerShell: $env:GEMINI_API_KEY="your-key"

python rag_arms/scripts/01_check_inputs.py
python rag_arms/scripts/02_build_index.py
python rag_arms/scripts/03_run_arm.py --arm vector_top5
python rag_arms/scripts/04_run_all_arms.py
python rag_arms/scripts/05_report.py
```

The page, started from the `rag_arms` folder:

```
cd rag_arms
uvicorn serving.app:app --reload
```

The tests, offline, from the repository root:

```
python -m pytest rag_arms/tests -q
```

Every script starts with the same three lines so it can find the package from the repo
root:

```python
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
```

### Quota

Nine arms at 92 questions is about 740 answer calls. A free tier of 500 calls a day cannot
hold that in one go, so run the arms on separate days. `03_run_arm.py` appends one line per
question and skips question ids already in `rows.jsonl`, so a wall at question 60 costs 60
questions, not the whole arm.

## The files

```
rag_arms/
  README.md               this file
  requirements.txt        numpy, pyyaml, sentence-transformers, fastapi, uvicorn
  config.yaml             every tunable value: paths, models, top_k, windows, timeouts, prices, arms
  config.py               Settings, load_config, require
  corpus/index.py         Chunk, Window, RetrievedChunk, read_chunks, split_into_windows,
                          Embedder, ChunkIndex, the BM25 functions, file_fingerprint
  retrieval/arms.py       Retriever and one class per arm, Resources, load_resources,
                          build_arm, list_arms
  answering/answer.py     the prompt, the model call, parsing, and the evidence gate
  evaluation/score.py     ScoreRow, ArmSummary, the four metrics, percentile and summarise
  evaluation/run.py       read_questions, run_arm, append_row, load_done_ids, write_summary
  evaluation/report.py    cost, summaries, the table, the stratum table, winning_arm
  serving/app.py          the API and the page
  scripts/01_check_inputs.py    inputs in, their numbers printed
  scripts/02_build_index.py     chunks in, index out, seconds printed
  scripts/03_run_arm.py         one arm by name, resumable
  scripts/04_run_all_arms.py    every arm, then the table
  scripts/05_report.py          rows in, report files out, table printed
  tests/test_index.py           windows, dense search, word search, fingerprint
  tests/test_arms.py            every arm builds and holds the contract, offline
  tests/test_scoring.py         the gate, the metrics, the percentiles, the table
  data/qa/questions.jsonl       the 92 questions with gold evidence (committed)
  data/index/                   generated index, git-ignored
  data/runs/<arm>/              rows.jsonl and summary.json per arm, git-ignored
```

The packages have no `__init__.py`: Python 3 treats a folder as a namespace package, and
the alternative was five empty files whose only job is to exist.
