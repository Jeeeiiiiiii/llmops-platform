# 0011: Package the platform for air-gapped clusters with Zarf

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** infrastructure

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
Zarf v1.0 bundles images, charts, model weights and the index snapshot into one signed package deployed to a cluster with no outbound route.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| Hauler | registry mirroring | narrower scope | only images need moving |
| Manual registry mirror + Helm | no new tool | error-prone | one-off moves |

## Consequences
- Pros we get: One artefact to carry across the air gap; reproducible installs.
- Cons we accept: Another tool and a webhook in the cluster.
- What changes at real scale: The same, in IL5/IL6-style enclaves.

## Last revalidated
- 2026-11-21: KEEP. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
