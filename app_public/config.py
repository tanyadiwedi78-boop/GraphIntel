"""Settings for the public demo. Everything that changes sits here."""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CORPUS_DIR = APP_DIR / "corpus"

CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"
VECTORS_PATH = CORPUS_DIR / "vectors.npy"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"
MEASUREMENTS_PATH = CORPUS_DIR / "measurements.json"

# The same small model that made the vectors. A question must use the same one.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# How many chunks a question searches, and how many of them the answer may quote.
TOP_K = 5
ANSWER_CHUNKS = 3

# Below this combined score the app refuses instead of quoting something unrelated.
# The value was set by measuring the twenty-question set against the off-topic set:
# every off-topic question scores under it, and nineteen of the twenty real ones over it.
# See scripts/measure_public_demo.py and the README table.
MIN_SCORE = 0.42

# How many quoted passages one answer may carry.
MAX_ANSWER_PASSAGES = 3

# The example questions shown in the app. Each one is answerable from the corpus.
EXAMPLE_QUESTIONS = (
    "What were Apple's total net sales in 2022, in millions of dollars?",
    "Which reportable segment of Apple includes China mainland, Hong Kong and Taiwan?",
    "What does Amazon say about AWS segment net sales?",
    "How much did Microsoft spend on research and development?",
)
