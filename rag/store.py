"""Postgres + pgvector: index versions, chunks, and the answer audit log."""
import json
import uuid
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS index_versions (
    version text PRIMARY KEY, snapshot_sha text NOT NULL, chunk_size int NOT NULL, overlap int NOT NULL,
    embed_model text NOT NULL, embed_digest text NOT NULL, chunks int NOT NULL, dims int NOT NULL,
    built_utc timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS answers (
    answer_id uuid PRIMARY KEY, created_utc timestamptz NOT NULL DEFAULT now(),
    release_id text NOT NULL, index_version text NOT NULL, prompt_sha text NOT NULL,
    question text NOT NULL, answer text NOT NULL, citations jsonb NOT NULL, refused boolean NOT NULL,
    prompt_tokens int, output_tokens int, seconds real, trace_id text
);
ALTER TABLE index_versions ADD COLUMN IF NOT EXISTS embed_doc_prefix text NOT NULL DEFAULT '';
-- Which release is live, and the evidence each promotion was accepted on. Append-only.
CREATE TABLE IF NOT EXISTS promotions (
    promoted_utc timestamptz NOT NULL DEFAULT now(), release_id text NOT NULL, previous text,
    approved_by text NOT NULL, evidence jsonb NOT NULL
);
"""


@contextmanager
def connect(dsn: str):
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute(SCHEMA)
        register_vector(conn)
        yield conn


def index_exists(conn, version: str) -> bool:
    return conn.execute("SELECT 1 FROM index_versions WHERE version = %s", (version,)).fetchone() is not None


def create_chunk_table(conn, dims: int) -> None:
    # One table for all index versions. Exact (sequential) search on purpose: it's deterministic,
    # so a rerun returns the same chunks. At millions of chunks this becomes an HNSW index (per
    # index version, with a fixed dimension). The column is untyped so index versions built with
    # different embedding models (different dimensions) can sit side by side; `dims` is recorded
    # in index_versions instead.
    conn.execute("""CREATE TABLE IF NOT EXISTS chunks (
        index_version text NOT NULL, chunk_id text NOT NULL, label_id text NOT NULL,
        generic_name text NOT NULL, section text NOT NULL, text text NOT NULL,
        embedding vector NOT NULL, PRIMARY KEY (index_version, chunk_id))""")


def insert_chunks(conn, version: str, rows: list[tuple]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (index_version, chunk_id, label_id, generic_name, section, text, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            [(version, *r) for r in rows],
        )


def record_index(conn, version, snapshot_sha, chunk_size, overlap, embed_model, embed_digest, chunks, dims,
                 embed_doc_prefix=""):
    conn.execute(
        "INSERT INTO index_versions (version, snapshot_sha, chunk_size, overlap, embed_model, embed_digest, chunks, "
        "dims, embed_doc_prefix) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
        (version, snapshot_sha, chunk_size, overlap, embed_model, embed_digest, chunks, dims, embed_doc_prefix),
    )


def chunk_ids(conn, version: str) -> set[str]:
    if conn.execute("SELECT to_regclass('chunks')").fetchone()[0] is None:
        return set()
    return {r[0] for r in conn.execute("SELECT chunk_id FROM chunks WHERE index_version = %s", (version,))}


def dims_of(conn, version: str) -> int:
    return conn.execute("SELECT vector_dims(embedding) FROM chunks WHERE index_version = %s LIMIT 1",
                        (version,)).fetchone()[0]


def reusable_embeddings(conn, embed_digest: str, doc_prefix: str, chunk_ids: list[str]) -> dict:
    """Vectors already computed for these chunks by a finished index with the same embedding model and prefix.

    A chunk id hashes the label id, section, position and text, so the same id means the same input.
    Only finished index versions count (they're recorded last), so a crashed build is never reused.
    """
    rows = conn.execute(
        "SELECT DISTINCT ON (c.chunk_id) c.chunk_id, c.embedding FROM chunks c "
        "JOIN index_versions v ON v.version = c.index_version "
        "WHERE v.embed_digest = %s AND v.embed_doc_prefix = %s AND c.chunk_id = ANY(%s)",
        (embed_digest, doc_prefix, chunk_ids),
    ).fetchall()
    return {cid: vec for cid, vec in rows}


def current_champion(conn) -> str | None:
    row = conn.execute("SELECT release_id FROM promotions ORDER BY promoted_utc DESC LIMIT 1").fetchone()
    return row[0] if row else None


def record_promotion(conn, release_id: str, previous: str | None, approved_by: str, evidence: dict) -> None:
    conn.execute("INSERT INTO promotions (release_id, previous, approved_by, evidence) VALUES (%s, %s, %s, %s)",
                 (release_id, previous, approved_by, json.dumps(evidence)))


def search(conn, version: str, embedding, k: int) -> list[dict]:
    rows = conn.execute(
        "SELECT chunk_id, label_id, generic_name, section, text, embedding <=> %s::vector AS distance "
        "FROM chunks WHERE index_version = %s ORDER BY distance, chunk_id LIMIT %s",
        (embedding, version, k),
    ).fetchall()
    keys = ("chunk_id", "label_id", "generic_name", "section", "text", "distance")
    return [dict(zip(keys, r)) for r in rows]


def log_answer(conn, *, release_id, index_version, prompt_sha, question, answer, citations, refused,
               prompt_tokens, output_tokens, seconds, trace_id) -> str:
    answer_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO answers (answer_id, release_id, index_version, prompt_sha, question, answer, citations, "
        "refused, prompt_tokens, output_tokens, seconds, trace_id) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        (answer_id, release_id, index_version, prompt_sha, question, answer, json.dumps(citations),
         refused, prompt_tokens, output_tokens, seconds, trace_id),
    )
    return answer_id


def get_answer(conn, answer_id: str) -> dict | None:
    row = conn.execute(
        "SELECT answer_id, release_id, index_version, prompt_sha, question, answer, citations, refused "
        "FROM answers WHERE answer_id = %s", (answer_id,)).fetchone()
    if not row:
        return None
    keys = ("answer_id", "release_id", "index_version", "prompt_sha", "question", "answer", "citations", "refused")
    return dict(zip(keys, row))
