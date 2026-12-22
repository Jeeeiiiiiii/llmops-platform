# 0010: Releases are reviewed Git files applied by Argo CD

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** delivery

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
One file per release pins model digest, prompt version, index version, retriever settings and commit. A pull request is the approval; Argo CD applies it.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Registry approval status (SageMaker, Vertex) | managed | cloud only | on that cloud |
| CI pushes directly | simple | no review trail | non-regulated work |

## Consequences
- Pros we get: Approval and audit trail come from pull requests.
- Cons we accept: Slower than pushing directly.
- What changes at real scale: The same, plus a change-management system.

## Last revalidated
- 2026-11-21: KEEP. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
