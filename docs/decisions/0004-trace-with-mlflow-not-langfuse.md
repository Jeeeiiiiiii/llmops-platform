# 0004: Trace LLM calls with MLflow 3, not Langfuse

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** monitoring

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
MLflow 3.18 tracing for every answer (retrieval, prompt, generation, guardrails), linked to the release ID.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Langfuse (MIT, self-hosted) | best trace UI, prompt management, evals | needs ClickHouse (min 8 GiB) + Postgres + Redis + S3 | a team cluster with room to spare |
| Arize Phoenix | one container, OpenInference | Elastic License 2.0 | light self-hosting where ELv2 is fine |
| LangSmith | deep LangChain integration | self-hosting is enterprise-only | LangChain shops on SaaS |

## Consequences
- Pros we get: One service for tracing, prompts and evaluation; fits in memory and offline.
- Cons we accept: Trace UI less polished for nested agents.
- What changes at real scale: Langfuse or LangSmith as the team-wide LLM observability tool.

## Last revalidated
- 2026-11-21: CHANGE from the plan (Langfuse dropped). See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
