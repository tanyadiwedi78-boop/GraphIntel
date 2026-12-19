"""Offline tests for the question-answer path: steps 09, 10 and 11.

Every test here uses a fake embedder and a fake answer model. Nothing reaches the network,
no key is read, and no real record is touched: the point is the arithmetic and the
citation check, not the vendor.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from app.extraction import qa_support as qa

STEP_DIR = Path(__file__).resolve().parent.parent / "app" / "extraction"


def load_step(file_name):
    """Import app/extraction/<file_name> as a module; a numbered file cannot be imported."""
    module_name = "qa_path_" + Path(file_name).stem
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, STEP_DIR / file_name)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load " + file_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


step_09 = load_step("09_embed_chunks.py")
step_10 = load_step("10_retrieve_chunks.py")
step_11 = load_step("11_answer_question.py")


def write_json_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def records_file(tmp_path, chunk_ids):
    rows = [{"metadata": {"chunk_id": chunk_id}, "entities": []} for chunk_id in chunk_ids]
    return write_json_lines(tmp_path / "records.jsonl", rows)


def chunks_file(tmp_path, texts):
    rows = [{"chunk_id": chunk_id, "text": text} for chunk_id, text in texts.items()]
    return write_json_lines(tmp_path / "chunks.jsonl", rows)


MODEL = str(qa.DEFAULT_SETTINGS["embedding_model"])


def settings(top_k=5):
    merged = dict(qa.DEFAULT_SETTINGS)
    merged["top_k"] = top_k
    return merged


def unit(*values):
    """A vector of the length the fake embedder returns, scaled to length one."""
    length = math.sqrt(sum(value * value for value in values))
    return [value / length for value in values]


def test_cosine_is_one_for_the_same_direction_and_zero_for_unrelated_vectors():
    assert qa.cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert qa.cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert qa.cosine([0.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)


def test_cosine_stops_when_two_vectors_have_different_lengths():
    with pytest.raises(SystemExit) as raised:
        qa.cosine([1.0, 0.0], [1.0, 0.0, 0.0])
    assert "different models" in str(raised.value)


def test_search_puts_the_nearest_chunk_first_and_returns_only_top_k():
    store = {"model": "fake", "vectors": {
        "near": {"key": "k1", "values": unit(1.0, 0.1)},
        "far": {"key": "k2", "values": unit(0.0, 1.0)},
        "middle": {"key": "k3", "values": unit(1.0, 0.5)},
    }}
    found = qa.search(unit(1.0, 0.0), store, 2)
    assert [chunk_id for score, chunk_id in found] == ["near", "middle"]
    assert found[0][0] > found[1][0]


def test_a_saved_vector_is_reused_only_while_the_text_is_unchanged(tmp_path):
    path = tmp_path / "vectors.json"
    store = {"model": "fake-model", "vectors": {}}
    qa.put_vector(store, "c1", "the same words", "fake-model", [1.0, 2.0])
    qa.save_vectors(store, path)
    loaded = qa.load_vectors(path)
    assert qa.stored_vector(loaded, "c1", "the same words", "fake-model") == [1.0, 2.0]
    assert qa.stored_vector(loaded, "c1", "different words", "fake-model") is None
    assert qa.stored_vector(loaded, "c1", "the same words", "other-model") is None


def test_the_vectors_file_keeps_the_chunk_id_and_the_text_hash(tmp_path):
    path = tmp_path / "vectors.json"
    store = {"model": "fake-model", "vectors": {}}
    qa.put_vector(store, "chunk-abc", "words", "fake-model", [0.5, 0.5])
    qa.save_vectors(store, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["model"] == "fake-model"
    assert list(saved["vectors"]) == ["chunk-abc"]
    assert saved["vectors"]["chunk-abc"]["key"] == qa.vector_key("words", "fake-model")
    assert saved["vectors"]["chunk-abc"]["values"] == [0.5, 0.5]


def test_a_missing_vectors_file_is_an_empty_store_and_a_broken_one_stops(tmp_path):
    assert qa.load_vectors(tmp_path / "absent.json") == {"model": "", "vectors": {}}
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as raised:
        qa.load_vectors(broken)
    assert "not valid JSON" in str(raised.value)


def test_chunk_ids_come_from_the_newest_record_once_each(tmp_path):
    path = write_json_lines(tmp_path / "records.jsonl", [
        {"metadata": {"chunk_id": "c1"}, "entities": ["older"]},
        {"metadata": {"chunk_id": "c2"}, "entities": []},
        {"metadata": {"chunk_id": "c1"}, "entities": ["newer"]},
        {"metadata": {}, "entities": []},
    ])
    kept, older = qa.newest_records(path)
    assert older == 1
    assert qa.record_chunk_ids(kept) == ["c1", "c2"]
    assert kept[0]["entities"] == ["newer"]


def test_chunk_text_is_read_by_chunk_id(tmp_path):
    path = chunks_file(tmp_path, {"c1": "first text", "c2": "second text"})
    assert qa.chunk_texts(path) == {"c1": "first text", "c2": "second text"}


def test_the_embedding_step_embeds_once_and_reuses_on_the_second_run(tmp_path, monkeypatch, capsys):
    records = records_file(tmp_path, ["c1", "c2"])
    chunks = chunks_file(tmp_path, {"c1": "alpha text", "c2": "beta text"})
    vectors = tmp_path / "vectors.json"
    calls = []

    def fake_embed(text, task, loaded, key):
        calls.append(text)
        return [1.0, float(len(text))]

    monkeypatch.setattr(qa, "embed_text", fake_embed)
    monkeypatch.setattr(qa, "gemini_key", lambda: "test-key")
    first = step_09.main(["--records", str(records), "--chunks", str(chunks),
                          "--vectors", str(vectors)])
    first_out = capsys.readouterr().out
    assert first == 0
    assert calls == ["alpha text", "beta text"]
    assert "embedded this run" in first_out
    assert "2" in first_out.split("embedded this run")[1].split("\n")[0]
    assert vectors.exists()

    second = step_09.main(["--records", str(records), "--chunks", str(chunks),
                           "--vectors", str(vectors)])
    second_out = capsys.readouterr().out
    assert second == 0
    assert calls == ["alpha text", "beta text"]
    assert "reused from the vectors file" in second_out
    assert "2" in second_out.split("reused from the vectors file")[1].split("\n")[0]
    assert "nothing was called" in second_out


def test_the_embedding_step_embeds_again_when_the_chunk_text_changed(tmp_path, monkeypatch):
    records = records_file(tmp_path, ["c1"])
    vectors = tmp_path / "vectors.json"
    calls = []

    def fake_embed(text, task, loaded, key):
        calls.append(text)
        return [1.0, 1.0]

    monkeypatch.setattr(qa, "embed_text", fake_embed)
    monkeypatch.setattr(qa, "gemini_key", lambda: "test-key")
    step_09.main(["--records", str(records), "--chunks", str(chunks_file(tmp_path, {"c1": "before"})),
                  "--vectors", str(vectors)])
    step_09.main(["--records", str(records), "--chunks", str(chunks_file(tmp_path, {"c1": "after"})),
                  "--vectors", str(vectors)])
    assert calls == ["before", "after"]


def test_the_embedding_step_stops_without_a_key(tmp_path, monkeypatch, capsys):
    records = records_file(tmp_path, ["c1"])
    chunks = chunks_file(tmp_path, {"c1": "alpha text"})
    monkeypatch.setattr(qa, "gemini_key", lambda: "")
    code = step_09.main(["--records", str(records), "--chunks", str(chunks),
                         "--vectors", str(tmp_path / "vectors.json")])
    out = capsys.readouterr().out
    assert code == 1
    assert "GEMINI_API_KEY" in out
    assert not (tmp_path / "vectors.json").exists()


def test_the_retrieval_step_stops_when_no_vectors_exist(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qa, "gemini_key", lambda: "test-key")
    code = step_10.main(["--question", "what happened", "--vectors", str(tmp_path / "absent.json")])
    out = capsys.readouterr().out
    assert code == 1
    assert "09_embed_chunks.py" in out


def test_the_retrieval_step_prints_the_top_chunk_first(tmp_path, monkeypatch, capsys):
    vectors = tmp_path / "vectors.json"
    store = {"model": MODEL, "vectors": {}}
    qa.put_vector(store, "chunk-near", "near text", MODEL, unit(1.0, 0.0))
    qa.put_vector(store, "chunk-far", "far text", MODEL, unit(0.0, 1.0))
    qa.save_vectors(store, vectors)

    monkeypatch.setattr(qa, "gemini_key", lambda: "test-key")
    monkeypatch.setattr(qa, "embed_text", lambda text, task, loaded, key: unit(1.0, 0.05))
    code = step_10.main(["--question", "what happened", "--vectors", str(vectors)])
    out = capsys.readouterr().out
    assert code == 0
    assert out.index("chunk-near") < out.index("chunk-far")
    assert "Nothing was written" in out


def found_five():
    return [(0.9 - position * 0.1, "chunk-" + str(position)) for position in range(5)]


def test_a_cited_id_inside_the_five_is_accepted():
    verdict = step_11.judge('{"answer": "Both name Acme.", "chunk_ids": ["chunk-1", "chunk-3"]}',
                            found_five())
    assert verdict["verdict"] == "accepted"
    assert verdict["cited"] == ["chunk-1", "chunk-3"]
    assert verdict["answer"] == "Both name Acme."


def test_a_cited_id_outside_the_five_is_refused_and_named():
    verdict = step_11.judge('{"answer": "Both name Acme.", "chunk_ids": ["chunk-1", "chunk-9"]}',
                            found_five())
    assert verdict["verdict"] == "refused"
    assert "chunk-9" in verdict["reason"]
    assert "not one of the 5 retrieved chunks" in verdict["reason"]


def test_an_answer_that_cites_nothing_is_not_accepted():
    verdict = step_11.judge('{"answer": "Both name Acme.", "chunk_ids": []}', found_five())
    assert verdict["verdict"] == "nothing_found"
    assert "cited no chunk" in verdict["reason"]


def test_a_reply_that_is_not_json_is_refused():
    verdict = step_11.judge("Both name Acme.", found_five())
    assert verdict["verdict"] == "refused"
    assert "not a JSON object" in verdict["reason"]


def test_a_reply_without_the_chunk_ids_key_is_refused():
    verdict = step_11.judge('{"answer": "Both name Acme."}', found_five())
    assert verdict["verdict"] == "refused"
    assert "did not name the chunk ids" in verdict["reason"]


def test_a_reply_with_a_fenced_json_object_is_still_checked():
    fenced = '```json\n{"answer": "Acme.", "chunk_ids": ["chunk-2"]}\n```'
    verdict = step_11.judge(fenced, found_five())
    assert verdict["verdict"] == "accepted"


def run_answer_step(tmp_path, monkeypatch, reply):
    vectors = tmp_path / "vectors.json"
    store = {"model": MODEL, "vectors": {}}
    for position in range(5):
        qa.put_vector(store, "chunk-" + str(position), "text " + str(position), MODEL,
                      unit(1.0, float(position)))
    qa.save_vectors(store, vectors)
    chunks = chunks_file(tmp_path, {"chunk-" + str(position): "text " + str(position)
                                    for position in range(5)})
    monkeypatch.setattr(qa, "gemini_key", lambda: "test-key")
    monkeypatch.setattr(qa, "retrieve", lambda question, store, loaded, key: found_five())
    monkeypatch.setattr(qa, "answer_model", lambda loaded: (object(), "fake/free-model"))
    monkeypatch.setattr(qa, "ask", lambda client, system, user: reply)
    return step_11.main(["--question", "who does Acme work with", "--vectors", str(vectors),
                         "--chunks", str(chunks)])


def test_the_answer_step_prints_the_answer_and_exits_zero(tmp_path, monkeypatch, capsys):
    code = run_answer_step(tmp_path, monkeypatch,
                           '{"answer": "Acme works with Beta.", "chunk_ids": ["chunk-1"]}')
    out = capsys.readouterr().out
    assert code == 0
    assert "ANSWER" in out
    assert "Acme works with Beta." in out
    assert "fake/free-model" in out
    assert "Checked: every cited chunk id is one of the 5 retrieved chunks." in out


def test_the_answer_step_prints_the_refusal_and_exits_non_zero(tmp_path, monkeypatch, capsys):
    code = run_answer_step(tmp_path, monkeypatch,
                           '{"answer": "Acme works with Gamma.", "chunk_ids": ["chunk-7"]}')
    out = capsys.readouterr().out
    assert code == 1
    assert "REFUSED" in out
    assert "chunk-7" in out
    assert "The refusal is the result." in out
    assert "ANSWER\n" not in out


def test_the_answer_step_prints_no_answer_when_nothing_is_cited(tmp_path, monkeypatch, capsys):
    code = run_answer_step(tmp_path, monkeypatch, '{"answer": "Nothing here.", "chunk_ids": []}')
    out = capsys.readouterr().out
    assert code == 2
    assert "NO ANSWER FROM THESE CHUNKS" in out


def test_the_answer_step_stops_when_the_chunks_file_has_no_text(tmp_path, monkeypatch, capsys):
    vectors = tmp_path / "vectors.json"
    store = {"model": MODEL, "vectors": {}}
    qa.put_vector(store, "chunk-1", "text", MODEL, unit(1.0, 0.0))
    qa.save_vectors(store, vectors)
    monkeypatch.setattr(qa, "gemini_key", lambda: "test-key")
    monkeypatch.setattr(qa, "retrieve", lambda question, store, loaded, key: found_five())
    code = step_11.main(["--question", "who", "--vectors", str(vectors),
                         "--chunks", str(tmp_path / "no-chunks.jsonl")])
    out = capsys.readouterr().out
    assert code == 1
    assert "no text for it" in out
