# Decision revalidation: llmops-platform (2026-11-18)

**Depth:** standard (practitioner research reused from the 2026-11-17 model-hosting run; see Gaps)
**Scope:** whole project
**Constraints assumed:** laptop, no GPU, no LLM API key, public GitHub repo. Per earlier notes, this repo is a scaffold that hasn't been run end to end.

## Summary
| Verdict | Count |
|---|---|
| KEEP | 2 |
| WATCH | 1 |
| CHANGE | 2 |
| Build vs. reuse | 4 REUSE |

**Proposed actions (need approval):**
1. **Decide the repo's future.** Option A: archive it, or mark it "design scaffold, not run". Plan 03 (agent platform) replaces its gateway and guardrail parts, and model-hosting already runs a real LLM gateway. Option B: rebuild it on standard tools (below) and actually run it.
2. **Make the README honest now, whatever the decision.** It's public and says "production-grade". Replace that with "design scaffold (not run end to end)".
3. If kept: **update vLLM** from v0.4.1 (pinned in `serving/deployment.yaml`) to a current release (latest v0.34.0, 2026-11-16).

## Build vs. reuse
| Custom component | Job | Existing tools | Coverage | Verdict | Reason |
|---|---|---|---|---|---|
| `gateway/app.py` (~600 lines: API keys, rate limiting, prompt templates, streaming) | One API in front of the model with keys and limits | **Agent Router** (already running in model-hosting with per-team keys, token budgets, fallback); **LiteLLM**; **agentgateway**; Kong AI Gateway | full | **REUSE** | Your own model-hosting project already measured a standard gateway (+6.2 ms). |
| `guardrails/` (regex prompt-injection patterns, forbidden topics, PII redactor) | Block unsafe input and output | **NeMo Guardrails** (v0.24.1), **Presidio** (PII, v2.2.366), LLM Guard, Llama Prompt Guard / Llama Guard classifiers | full | **REUSE** | Regex lists for injection are known to be easy to evade; standard tools add classifier-based detection. |
| `evaluation/run_eval.py` (golden Q&A set, regression check) | Catch quality regressions | **Ragas** (v0.4.4), **promptfoo** (0.125.1), DeepEval | full | **REUSE** (keep the golden set) | The dataset is the valuable part; the runner should be a standard tool in CI. |
| Own Helm charts for vLLM, Qdrant and the gateway | Deploy the stack | vLLM's official production-stack Helm chart; KServe `LLMInferenceService` / llm-d; Qdrant's official Helm chart | full | **REUSE** | Upstream charts are maintained; yours aren't tested. |

**Whole project:** self-hosted LLM platforms now come as products and reference stacks (vLLM production-stack, KServe + llm-d, OpenShift AI). A rebuild should assemble those and measure them, rather than reimplement them.

## Decisions

### "Production-grade" claim on a scaffold — **CHANGE**
- Conflicts with the public-content rule "only claim measured results" (action 2).

### vLLM v0.4.1 — **CHANGE**
- **Latest:** v0.34.0 (2026-11-16). Thirty minor releases behind, in the fastest-moving area of the stack.

### Qdrant for vectors — **KEEP**
- **Latest:** v1.20.2 (2026-11-16). Requirements allow `qdrant-client <2`. Still a standard choice (rag-lab also uses it).

### sentence-transformers < 4 — **WATCH**
- **Latest:** v6.3.0 (2026-11-11). Two majors behind; matters only if the repo is kept.

### Prometheus metrics, Grafana dashboards — **KEEP**
- Fine as a design; not run.

**Sources:** GitHub releases (vllm, qdrant, sentence-transformers, NeMo-Guardrails, presidio, ragas, promptfoo) checked 2026-11-18; gateway comparisons in `../model-hosting/docs/decisions/revalidation-2026-11-17.md` (r/kubernetes LLM gateway thread, r/LLMDevs LiteLLM threads).

## Gaps
- No new Reddit/HN research on guardrail tools this run.
- LLM Guard's current repository location not confirmed (the old URL returned 404).
- vLLM production-stack chart and llm-d versions not checked.
