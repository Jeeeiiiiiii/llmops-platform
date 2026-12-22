# 0002: GPU serving (vLLM) is out of scope here

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** serving

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
No GPU serving in this repo. The README names vLLM v0.34 as what a GPU deployment would use; the GPU numbers are plan 01's job.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| vLLM | standard GPU LLM server | needs a GPU | GPU available |
| SGLang / TGI | alternatives on GPU | same | team standard |

## Consequences
- Pros we get: The project stays runnable on a laptop.
- Cons we accept: No GPU throughput numbers here.
- What changes at real scale: vLLM with autoscaling on queue depth.

## Last revalidated
- 2026-11-21: OUT OF SCOPE. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
