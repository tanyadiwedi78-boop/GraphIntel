"""Phase 1 step 2: embed the windows and save the index.

Run from the repository root:
    python rag_arms/scripts/02_build_index.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_arms.config import Settings, load_config
from rag_arms.corpus.index import ChunkIndex, Embedder, read_chunks


def build_index(settings: Settings) -> Tuple[ChunkIndex, float]:
    """Read the chunks, embed the windows, and save the index. Returns it and the seconds it took."""
    chunks = read_chunks(settings.corpus_path)
    embedder = Embedder(settings.embedding_model, settings.embedding_batch_size)
    index = ChunkIndex()

    started = time.perf_counter()
    index.build(chunks, settings, embedder)
    index.save(settings.index_dir)
    seconds = time.perf_counter() - started
    return index, seconds


def print_index_stats(index: ChunkIndex, seconds: float) -> None:
    """What was built, how long it took, and where it went."""
    print(f"  chunks                {len(index.chunks)}")
    print(f"  windows               {len(index.windows)}")
    print(f"  vectors               {index.vectors.shape[0]} x {index.vectors.shape[1]}")
    print(f"  word terms            {len(index.stats.document_frequency)}")
    print(f"  build seconds         {seconds:.1f}")
    fingerprint = index.fingerprint()
    print(f"  corpus sha256         {str(fingerprint.get('sha256', ''))[:16]}")


def main() -> int:
    """Build and save the index, then print its numbers."""
    settings = load_config()
    print("rag_arms index")
    print(f"  model                 {settings.embedding_model}")
    print(f"  index dir             {settings.index_dir}")
    index, seconds = build_index(settings)
    print("")
    print_index_stats(index, seconds)
    print("")
    print(f"index built: {len(index.windows)} windows in {seconds:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
