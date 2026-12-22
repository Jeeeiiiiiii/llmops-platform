# 0001: Serve the generator, judge and embedding models on CPU with Ollama

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** serving

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
Ollama v0.40.16 (MIT). Generator Qwen3 4B (fallback Qwen3 1.7B, alternative Granite 4.1 3B); a small Apache-2.0 embedding model. Model digests are pinned in each release manifest; generation uses temperature 0 and a fixed seed.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| llama.cpp server | lighter, finer control | more setup | Ollama outputs aren't reproducible |
| vLLM (GPU) | throughput, continuous batching, production standard | needs a GPU | a GPU is available (plan 01) |
| Hosted model API | quality | no air-gap, data leaves | no air-gap or PHI requirement |

## Consequences
- Pros we get: One small binary, offline, pinned digests.
- Cons we accept: Small models answer worse than hosted ones; CPU latency is seconds per answer.
- What changes at real scale: vLLM or TGI on GPUs behind the same gateway.

## Last revalidated
- 2026-11-21: KEEP (model choice WATCH). See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
- 2026-11-21 (M1 measurements, laptop on battery, Intel Core Ultra 7 266V, Docker 8 CPUs):
  - qwen3:4b reads the prompt at ~42 tokens/s and generates at ~6 tokens/s, so ~45 s per answer with 5 retrieved chunks.
  - Embedding speed per ~150-token chunk: qwen3-embedding:0.6b 1.2–2.4 s, embeddinggemma:300m 0.86 s, nomic-embed-text 0.37 s.
  - At 1.2 s per chunk, the full 14,344-chunk index would take about 5 hours, so the embedding model and corpus size are being revisited.
  - Battery-power numbers are unreliable (the same call varied 2×), so re-measure on mains power before deciding.
