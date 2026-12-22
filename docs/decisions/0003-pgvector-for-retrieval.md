# 0003: Store embeddings in Postgres with pgvector

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** data

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
Postgres with pgvector ≥ 0.8.2. The same Postgres holds the MLflow backend store and the answer audit log.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Qdrant | fast payload filtering, quantization | one more service | multi-tenant or heavily filtered retrieval |
| Chroma | quick prototypes | weaker operations story | notebooks |
| Weaviate | hybrid BM25 + vector | heavier | keyword-heavy corpora |

## Consequences
- Pros we get: One database to back up, secure and package for the air gap.
- Cons we accept: Slower than a dedicated engine at large scale.
- What changes at real scale: Qdrant or a managed vector store past a few million chunks.

## Last revalidated
- 2026-11-21: CHANGE from the plan (Qdrant dropped). See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
