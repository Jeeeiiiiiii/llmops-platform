# 0013: Use a pinned snapshot of openFDA drug labels as the corpus

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** data

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
A fixed snapshot of a few hundred drug labels from openFDA (CC0 1.0), deduplicated, with its SHA-256 recorded and shipped inside the air-gapped package.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| CMS manuals | also US government, public domain | PDF-heavy | billing/coverage questions |
| Synthetic clinical notes | PHI-like text for guardrail tests | synthetic | testing PII redaction (used as test data only) |

## Consequences
- Pros we get: Real, redistributable, regulated-domain text.
- Cons we accept: Repetitive text; the GMDN exception on openFDA must be noted (device data, not used).
- What changes at real scale: The organisation's own documents under access control.

## Last revalidated
- 2026-11-21: KEEP. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
