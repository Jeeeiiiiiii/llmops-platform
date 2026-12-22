# 0008: Guardrails: Presidio for PII/PHI, a NeMo Guardrails input rail for injection

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** security

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
Presidio 2.2 on input and output; NeMo Guardrails 0.25 with only an input rail, telemetry disabled. LLM Guard is not used (archived July 2026).

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| LLM Guard | many scanners | archived July 2026 | never now |
| Guardrails AI | output validation | different focus | structured outputs |
| Bedrock Guardrails / Azure Content Safety | managed | cloud only | on that cloud |

## Consequences
- Pros we get: Maintained, standard tools.
- Cons we accept: Each NeMo rail is an extra LLM call on CPU.
- What changes at real scale: Managed guardrail services or a dedicated injection classifier.

## Last revalidated
- 2026-11-21: KEEP (NeMo WATCH). See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
