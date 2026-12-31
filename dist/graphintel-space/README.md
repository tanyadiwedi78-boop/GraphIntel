---
title: GraphIntel
emoji: "🔎"
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# GraphIntel

Ask a question over Advanced Micro Devices, Alphabet, Amazon, Apple, Meta Platforms, Microsoft, NVIDIA, Oracle and Tesla 10-K filings. Every answer shows which
path answered it (passages, graph or both) and the chunks behind it.

Built from the GraphIntel repository by `serve/build_space.py`. The bundle this page
reads was built at 2026-12-30 12:13 from 1887 chunks, 1336 of them with vectors, and
a graph of 1702 nodes and 2497 edges.

Secrets: set `GEMINI_API_KEY` (and optionally `OPENROUTER_API_KEY`, `GROQ_API_KEY`) in
this Space's settings. With no key the page still answers, quoting the filing sentence it
found and saying it was quoted rather than written.

When the answering model is unavailable - the provider returns 503, the key is missing or
a rate limit is hit - the page quotes the nearest passage with its chunk id and says on the
page that it quoted rather than answered. A quoted sentence cannot be wrong about a fact
it does not state.
