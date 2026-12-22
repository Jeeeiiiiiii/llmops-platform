from pathlib import Path

import yaml

from rag import release

BASE = {
    "release": "rx", "generator": {"model": "m", "digest": "g1", "seed": 7, "temperature": 0.0},
    "embedding": {"model": "e", "digest": "e1"}, "prompt": {"file": "prompts/grounded-answer-v1.txt"},
    "index": {"snapshot_sha256": "abc", "chunk_size": 800, "overlap": 100},
    "retrieval": {"top_k": 5, "max_distance": 0.6},
}


def write(tmp_path: Path, d: dict) -> Path:
    p = tmp_path / f"{d['release']}.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return p


def test_index_version_depends_only_on_index_inputs(tmp_path):
    a = release.load(write(tmp_path, BASE))
    other_prompt = dict(BASE, release="ry", generator=dict(BASE["generator"], seed=9))
    b = release.load(write(tmp_path, other_prompt))
    assert a.index_version == b.index_version
    new_chunks = dict(BASE, release="rz", index=dict(BASE["index"], chunk_size=500))
    assert release.load(write(tmp_path, new_chunks)).index_version != a.index_version
    new_embed = dict(BASE, release="rw", embedding={"model": "e", "digest": "e2"})
    assert release.load(write(tmp_path, new_embed)).index_version != a.index_version


def test_pin_digests_round_trip(tmp_path):
    p = write(tmp_path, dict(BASE, generator=dict(BASE["generator"], digest=""), embedding={"model": "e", "digest": ""}))
    release.pin_digests(p, "gdigest", "edigest")
    r = release.load(p)
    assert (r.generator_digest, r.embed_digest) == ("gdigest", "edigest")


def test_document_prefix_is_part_of_the_index_version(tmp_path):
    a = release.load(write(tmp_path, BASE))
    with_prefix = dict(BASE, release="rp", embedding={"model": "e", "digest": "e1", "document_prefix": "search_document: "})
    b = release.load(write(tmp_path, with_prefix))
    assert a.index_version != b.index_version
    only_query = dict(BASE, release="rq", embedding={"model": "e", "digest": "e1", "query_prefix": "search_query: "})
    assert release.load(write(tmp_path, only_query)).index_version == a.index_version
