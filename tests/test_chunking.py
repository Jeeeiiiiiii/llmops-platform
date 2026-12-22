import json

from rag.chunking import chunks_from_snapshot, split_text


def test_short_text_is_one_chunk():
    assert split_text("Take with food.", 800, 100) == ["Take with food."]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} about dosing." for i in range(200))
    chunks = split_text(text, 300, 50)
    assert all(len(c) <= 300 for c in chunks)
    assert len(chunks) > 5
    # consecutive chunks share text (the overlap)
    assert chunks[0][-20:].split()[-1] in chunks[1]


def test_very_long_sentence_is_cut():
    chunks = split_text("x" * 2000, 800, 100)
    assert all(len(c) <= 800 for c in chunks) and len(chunks) == 3


def test_chunk_ids_are_stable(tmp_path):
    doc = {"id": "L1", "generic_name": "aspirin", "sections": {"warnings": "Do not use. " * 200}}
    p = tmp_path / "s.jsonl"
    p.write_text(json.dumps(doc) + "\n", encoding="utf-8")
    a = [c.chunk_id for c in chunks_from_snapshot(p, 400, 50)]
    b = [c.chunk_id for c in chunks_from_snapshot(p, 400, 50)]
    assert a == b and len(set(a)) == len(a)
    assert all(c.text.startswith("aspirin (warnings):") for c in chunks_from_snapshot(p, 400, 50))
