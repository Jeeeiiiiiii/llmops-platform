# 0012: Sign images and verify them at admission

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** security

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
cosign signatures and SBOMs for every image; Kyverno verifies signatures at admission. Reused from fintech-payment-platform.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Sigstore policy-controller | Sigstore-native admission | one more controller | no Kyverno already |
| Notary v2 | OCI-native signatures | less common | Azure-heavy shops |

## Consequences
- Pros we get: Proven pattern; matches the supply-chain theme.
- Cons we accept: Key management in an air gap must be planned.
- What changes at real scale: Keyless signing with an internal Fulcio/Rekor.

## Last revalidated
- 2026-11-21: KEEP. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
