# 0007: Gate releases on Ragas metrics and a judge calibrated against human labels

**Status:** proposed (pre-build, Milestone 0)
**Date decided:** 2026-11-21
**Area:** evaluation

## Context
Rebuild of llmops-platform as a regulated RAG release platform (plan 06). Constraints: laptop with ~7.5 GB Docker, no GPU, no cloud credentials, and an air-gapped mode with no outbound network.

## Decision
Ragas 0.4 for retrieval and faithfulness metrics; a local LLM judge; ~100 human-labelled items to measure judge agreement (Cohen's kappa plus accuracy, precision and recall); model-signoff's paired-bootstrap rule decides pass/review/fail. The judge may block a release but never approve one on its own if kappa is below an agreed threshold.

## Alternatives considered
| Option | Better at | Worse at | Would choose it when |
|---|---|---|---|
| DeepEval | pytest-native CI gating, many metrics | fewer retrieval-specific metrics | CI-first teams |
| promptfoo | red-team and prompt comparison, CLI | Node toolchain, no retrieval metrics | adversarial suites (maybe M5) |
| Managed evaluation (Bedrock, Foundry, Databricks) | integrated | cloud only | on that cloud |

## Build vs. reuse
What a real team would use: Databricks Agent Evaluation or the cloud's evaluation service. Custom part: the decision rule and the calibration report.

## Consequences
- Pros we get: A gate whose trustworthiness is measured, not assumed.
- Cons we accept: One labeller, so human-human agreement can't be measured; small judge models may agree poorly.
- What changes at real scale: Several labellers, Fleiss' kappa, a stronger judge model.

## Last revalidated
- 2026-11-21: KEEP. See [revalidation-2026-11-21.md](revalidation-2026-11-21.md).
