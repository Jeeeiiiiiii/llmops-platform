# 0006: Canary releases through Envoy Gateway route weights, guarded by our own rollback check

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** delivery

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
Each release is its own answer-service Deployment. An HTTPRoute splits traffic; a small guard (from model-hosting) reads the services' Prometheus metrics (groundedness sample, refusal rate, latency, cost per query) and rolls back. No LLM proxy.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Argo Rollouts + analysis | standard progressive delivery | fights Argo CD over the route unless configured carefully | teams already on Rollouts |
| Flagger | automated canary analysis | another controller | Flux shops |
| LiteLLM proxy | many providers, budgets | two PyPI compromises in 2026; not needed for one local model | many hosted providers, with pinned, verified versions |

## Build vs. reuse
What a real team would use: Argo Rollouts or Flagger. The guard stays because its signals are LLM-specific and it already avoids the Argo CD conflict (model-hosting ADR 0006).

## Consequences
- Pros we get: Reuses proven parts; nothing new to trust in the supply chain.
- Cons we accept: Own guard to maintain.
- What changes at real scale: Argo Rollouts with Prometheus analysis templates.

## Last revalidated
- 2026-11-21: KEEP. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
