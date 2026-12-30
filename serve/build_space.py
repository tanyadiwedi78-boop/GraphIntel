"""Assemble the folder that becomes the Space, and upload it when asked.

The Space is not this repository. It is a small folder holding the app, the bundle and a
two-line Dockerfile, so a free CPU host can start it in seconds without the extraction
stack, the tests or the corpus pipeline.

What goes in: serve/app.py, engine.py, router.py, answer.py, the page, the bundle, and
chain.json, which is the provider order and the model ids copied out of
configs/backend.yaml. Nothing here invents a model id: if that file names no provider,
the Space answers by quoting the evidence and says so.

Run:  python serve/build_space.py
      python serve/build_space.py --out dist/graphintel-space
      HF_TOKEN=hf_... python serve/build_space.py --upload --repo-id <account>/graphintel
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))

from serve import answer

DEFAULT_BUNDLE = HERE / "artifacts" / "bundle.json.gz"
DEFAULT_OUT = REPO_ROOT / "dist" / "graphintel-space"
SPACE_FILES = ("app.py", "engine.py", "router.py", "answer.py", "__init__.py")

DOCKERFILE = """FROM python:3.11-slim

WORKDIR /app
RUN useradd -m -u 1000 user
COPY --chown=user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user . /app
USER user
ENV PORT=7860
EXPOSE 7860
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "7860"]
"""

REQUIREMENTS = """# The page needs a web framework and nothing else: no sentence-transformers,
# no numpy, no Neo4j driver. The vectors are already in the bundle.
fastapi>=0.110
uvicorn>=0.29
"""

SPACE_README = """---
title: GraphIntel
emoji: "\U0001F50E"
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# GraphIntel

Ask a question over {companies} {forms} filings. Every answer shows which
path answered it (passages, graph or both) and the chunks behind it.

Built from the GraphIntel repository by `serve/build_space.py`. The bundle this page
reads was built at {built_at} from {chunks} chunks, {vectors} of them with vectors, and
a graph of {nodes} nodes and {edges} edges.

Secrets: set `GEMINI_API_KEY` (and optionally `OPENROUTER_API_KEY`, `GROQ_API_KEY`) in
this Space's settings. With no key the page still answers, quoting the filing sentence it
found and saying it was quoted rather than written.

When the answering model is unavailable - the provider returns 503, the key is missing or
a rate limit is hit - the page quotes the nearest passage with its chunk id and says on the
page that it quoted rather than answered. A quoted sentence cannot be wrong about a fact
it does not state.
"""


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """Where the bundle is, where the folder goes, and whether to upload it."""
    parser = argparse.ArgumentParser(description="Build the Hugging Face Space folder.")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE), help="the bundle to ship")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="the folder to write")
    parser.add_argument("--upload", action="store_true",
                        help="create the Space and upload the folder (needs HF_TOKEN)")
    parser.add_argument("--repo-id", default="", help="the Space, as account/name")
    parser.add_argument("--private", action="store_true", help="create the Space private")
    return parser.parse_args(argv)


def chain_document() -> Dict[str, Any]:
    """The provider chain copied out of configs/backend.yaml, with no id invented."""
    providers: List[Dict[str, Any]] = []
    for spec in answer.load_chain(REPO_ROOT):
        provider = str(spec.get("provider") or "")
        model = str(spec.get("model") or "")
        if not provider or not model:
            continue
        providers.append({"provider": provider, "model": model,
                          "max_output_tokens": spec.get("max_output_tokens")})
    return {"source": "configs/backend.yaml", "providers": providers}


def companies_phrase(document: Dict[str, Any]) -> str:
    """The companies the bundle holds, as a sentence reads them: A, B and C."""
    names = [str(name) for name in (document.get("companies") or []) if str(name).strip()]
    if not names:
        return "public company"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def build_folder(bundle_path: Path, out: Path) -> Dict[str, Any]:
    """Write the Space folder and return what went into it."""
    if not bundle_path.exists():
        raise SystemExit("No bundle at " + str(bundle_path) + ".\nRun python serve/bundle.py "
                         "first: the Space serves that file and nothing else.")
    raw = bundle_path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    document = json.loads(raw.decode("utf-8"))
    counts = document.get("counts") or {}
    if out.exists():
        shutil.rmtree(out)
    package = out / "serve"
    package.mkdir(parents=True)
    for name in SPACE_FILES:
        shutil.copy2(HERE / name, package / name)
    (package / "page").mkdir()
    shutil.copy2(HERE / "page" / "index.html", package / "page" / "index.html")
    (package / "artifacts").mkdir()
    shutil.copy2(bundle_path, package / "artifacts" / "bundle.json.gz")
    chain = chain_document()
    (package / "chain.json").write_text(json.dumps(chain, indent=2) + "\n", encoding="utf-8")
    (out / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (out / "README.md").write_text(
        SPACE_README.format(built_at=str(document.get("built_at") or "")[:16].replace("T", " "),
                            chunks=counts.get("chunks", 0),
                            vectors=counts.get("chunks_with_vector", 0),
                            nodes=counts.get("nodes", 0), edges=counts.get("edges", 0),
                            companies=companies_phrase(document),
                            forms="/".join(document.get("forms") or []) or "10-K"),
        encoding="utf-8")
    (out / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    return {"folder": str(out), "bytes": size, "chain": chain,
            "bundle": {"chunks": counts.get("chunks", 0),
                       "vectors": counts.get("chunks_with_vector", 0),
                       "nodes": counts.get("nodes", 0), "edges": counts.get("edges", 0)}}


def upload(folder: Path, repo_id: str, private: bool) -> str:
    """Create the Space if it does not exist and upload the folder. Returns its URL."""
    if not repo_id or "/" not in repo_id:
        raise SystemExit("Pass --repo-id as account/name, for example tanyadiwedi/graphintel.")
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SystemExit("huggingface_hub is not installed here. Run:\n"
                         "  pip install huggingface_hub\n"
                         "then the same command again with --upload.") from None
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker",
                    private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="space",
                      commit_message="GraphIntel live link")
    return "https://huggingface.co/spaces/" + repo_id


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    built = build_folder(Path(args.bundle), Path(args.out))
    print("")
    print("The Space folder")
    print("  " + "folder".ljust(24) + built["folder"])
    print("  " + "size".ljust(24) + format(built["bytes"] / 1048576.0, ".1f") + " MB")
    print("  " + "bundle".ljust(24) + str(built["bundle"]["chunks"]) + " chunks, "
          + str(built["bundle"]["vectors"]) + " vectors, "
          + str(built["bundle"]["nodes"]) + " nodes, "
          + str(built["bundle"]["edges"]) + " edges")
    chain = built["chain"]["providers"]
    print("  " + "answer chain".ljust(24)
          + (", ".join(spec["provider"] + "/" + spec["model"] for spec in chain)
             if chain else "none: the page will quote the evidence, not call a model"))
    print("")
    if not chain:
        print("  configs/backend.yaml names no provider, so the Space has no model to call.")
        print("  Fill one in and run this again to give the page a written answer.")
        print("")
    if args.upload:
        url = upload(Path(args.out), args.repo_id, args.private)
        print("  Uploaded. The Space builds in a minute or two, then:")
        print("  " + url)
        print("")
        print("  Set the key in the Space's settings (Settings, then Variables and secrets):")
        print("  GEMINI_API_KEY. With no key the page quotes the filing instead of writing.")
    else:
        print("  Next, either upload it:")
        print("    HF_TOKEN=hf_... python serve/build_space.py --upload --repo-id account/name")
        print("  or push the folder yourself, from inside it:")
        print("    git init && git remote add origin https://huggingface.co/spaces/account/name")
        print("    git add -A && git commit -m \"GraphIntel live link\" && git push -u origin main")
        print("")
        print("  To see it before uploading, run the same app on this machine:")
        print("    BUNDLE_PATH=" + str(Path(args.bundle)) + " uvicorn serve.app:app --port 8000")
    print("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
