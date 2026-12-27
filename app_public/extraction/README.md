# Not here on purpose

The extraction stages are in `app/extraction/`, at the repository root: the numbered files
`01_select_chunks.py` through `13_score.py`, with their helpers beside them. That is where
she works on them and where `app/extraction/README.md` documents every stage.

This folder exists so the layout of `app_public/` is honest about what the page does and
does not contain: the page reads the corpus that extraction already produced, it never runs
extraction, and nothing under `app_public/` imports `app/extraction`. Two copies of the
extraction code would be two things to keep in step.
