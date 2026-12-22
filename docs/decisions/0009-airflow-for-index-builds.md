# 0009: Build and version the document index with Airflow

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** pipelines

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
Airflow 3.4 with LocalExecutor, scaled to zero except while an index build runs. Each run writes a new index version (snapshot SHA, chunking settings, embedding model digest).

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Argo Workflows | light, Kubernetes-native, already proven in model-signoff | less common in job posts | memory is tight (fallback) |
| Dagster | asset-centric, lineage | another tool to learn | data-asset teams |
| Prefect | simple Python flows | smaller ecosystem | small teams |

## Consequences
- Pros we get: Covers a tool named in 30% of US MLOps posts.
- Cons we accept: Airflow wants ≥ 4 GB in its own Compose guide.
- What changes at real scale: Managed Airflow (MWAA, Cloud Composer).

## Last revalidated
- 2026-11-21: WATCH. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
