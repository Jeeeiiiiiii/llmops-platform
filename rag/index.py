"""Build one index version from the pinned snapshot. Idempotent: an existing version is never rebuilt."""
import hashlib
import time
from pathlib import Path

from . import store
from .chunking import chunks_from_snapshot
from .config import REPO_ROOT, Settings
from .llm import Ollama
from .release import Release

BATCH = 32


def snapshot_path(settings: Settings, rel: Release) -> Path:
    """The release names its snapshot file; RAG_SNAPSHOT overrides the default one (air-gapped installs)."""
    default = "data/snapshot/labels.jsonl"
    return settings.snapshot if rel.snapshot_file == default else REPO_ROOT / rel.snapshot_file


def snapshot_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(settings: Settings, rel: Release, log=print) -> dict:
    snap = snapshot_path(settings, rel)
    actual = snapshot_sha(snap)
    if actual != rel.snapshot_sha:
        raise ValueError(f"snapshot hash {actual[:12]} doesn't match release {rel.release} ({rel.snapshot_sha[:12]})")
    ollama = Ollama(settings.ollama_url)
    digest = ollama.digest(rel.embed_model)
    if rel.embed_digest and digest != rel.embed_digest:
        raise ValueError(f"embedding model digest changed: {digest[:12]} != pinned {rel.embed_digest[:12]}")
    version = rel.index_version
    with store.connect(settings.pg_dsn) as conn:
        if store.index_exists(conn, version):
            log(f"{version} already built")
            return {"version": version, "built": False}
        chunks = list(chunks_from_snapshot(snap, rel.chunk_size, rel.overlap))
        log(f"{version}: {len(chunks)} chunks to embed with {rel.embed_model}")
        started, dims, reused = time.time(), None, 0
        # Resume: a build that crashed left its finished batches behind (it is not recorded as built,
        # so nothing serves it). Their rows are kept and only the rest is embedded.
        done = store.chunk_ids(conn, version)
        if done:
            log(f"  resuming: {len(done)} chunks already stored")
            dims = store.dims_of(conn, version)
        for i in range(0, len(chunks), BATCH):
            batch = [c for c in chunks[i:i + BATCH] if c.chunk_id not in done]
            if not batch:
                continue
            # An incremental build: chunks unchanged since an earlier index aren't embedded again.
            known = store.reusable_embeddings(conn, digest, rel.embed_doc_prefix, [c.chunk_id for c in batch])
            todo = [c for c in batch if c.chunk_id not in known]
            fresh = ollama.embed(rel.embed_model, [rel.embed_doc_prefix + c.text for c in todo]) if todo else []
            by_id = {**known, **{c.chunk_id: v for c, v in zip(todo, fresh)}}
            vectors = [by_id[c.chunk_id] for c in batch]
            reused += len(known)
            if dims is None:
                dims = len(vectors[0])
                store.create_chunk_table(conn, dims)
            store.insert_chunks(conn, version, [
                (c.chunk_id, c.label_id, c.generic_name, c.section, c.text, v) for c, v in zip(batch, vectors)])
            if (i // BATCH) % 25 == 0:
                log(f"  {i + len(batch)}/{len(chunks)} ({time.time() - started:.0f}s)")
        # Recorded last, so a crashed build is never mistaken for a finished one.
        store.record_index(conn, version, actual, rel.chunk_size, rel.overlap, rel.embed_model, digest, len(chunks), dims,
                           rel.embed_doc_prefix)
        log(f"{version} built: {len(chunks)} chunks ({reused} reused), {dims} dims, {time.time() - started:.0f}s")
        return {"version": version, "built": True, "chunks": len(chunks), "reused": reused,
                "seconds": round(time.time() - started)}
