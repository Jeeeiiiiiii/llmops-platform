# 0005: Use MLflow 3 for the prompt registry, release records and GenAI evaluation

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** evaluation

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
MLflow 3.18: prompt registry for versioned prompts, LoggedModel as the release record, mlflow.genai.evaluate for scoring. Same version as model-signoff and model-hosting.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Langfuse prompts + evals | non-engineer friendly | see 0004 | Langfuse is already running |
| Bedrock / Foundry / Databricks evaluation | managed, integrated | cloud only | on that cloud |
| Prompts in Git only | simplest | no link to runs and scores | tiny teams |

## Build vs. reuse
What a real team would use: Databricks Agent Evaluation + MLflow, or the cloud's managed evaluation. This project wraps MLflow and adds only the release link and the reproduce command.

## Consequences
- Pros we get: Prompts, scores and releases are linked in one place.
- Cons we accept: MLflow's GenAI APIs still move between versions.
- What changes at real scale: Managed MLflow (SageMaker or Databricks).

## Last revalidated
- 2026-11-21: KEEP. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
