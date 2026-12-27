# Graph answers (empty until the graph data is committed)

This folder will hold the second answer path: the same question answered from the knowledge
graph instead of the passage index, so the page can show both side by side.

What goes in it, and where it comes from:

| file | source in this repo | built by |
| --- | --- | --- |
| the resolved entities | `data/extraction_phase/entities.json` | `app/extraction/04_resolve.py` |
| the edges | `data/extraction_phase/graph_edges.json` | `app/extraction/05_write_graph.py` |
| the chunks the edges point at | `data/extraction_phase/chunks.jsonl` | `app/extraction/01_select_chunks.py` |

None of those files is in the repository today: `data/` is gitignored and the extraction
run lives only on the laptop that produced it. The folder is empty on purpose rather than
carrying a stand-in graph, because a graph answer over invented edges would look like a
result and be worth nothing.

When the files land here, this folder gets one small module that walks two hops from the
entities a question names, returns the edges with their `source_chunk_id`, and hands them
to the same quoting step the vector path uses, so both answers cite chunks the same way.
