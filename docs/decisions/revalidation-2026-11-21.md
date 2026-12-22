# Decision revalidation: llmops-platform rebuild (2026-11-21)

**Depth:** standard
**Scope:** the planned stack for the rebuild (plan `../../../project-plans/06-regulated-rag-release.md`), before any code is written (Milestone 0). It builds on `revalidation-2026-11-18.md`, which found the old scaffold's custom gateway, guardrails, evaluation runner and Helm charts should be REUSE.
**Constraints assumed:** laptop, Docker limited to ~7.5 GB (measured: 8,113,491,968 bytes total), no GPU, no cloud credentials. The air-gapped mode must work with no outbound network.

## Summary
| Verdict | Count |
|---|---|
| KEEP | 9 |
| WATCH | 4 |
| CHANGE (vs. the plan) | 3 |
| OUT OF SCOPE | 1 |
| Build vs. reuse | 3 WRAP, 1 JUSTIFIED BUILD |

**Changes to the plan (need approval):**
1. **Drop Langfuse; trace with MLflow 3 instead.** Self-hosted Langfuse (v3+) needs ClickHouse, which its own sizing guide puts at a minimum of 8 GiB of memory, plus Postgres, Redis and S3. That alone is more than the whole Docker budget. MLflow 3 (already in the stack) does tracing, the prompt registry and GenAI evaluation, so there's one fewer service. Arize Phoenix is the light alternative (one container, but Elastic License 2.0). See ADR 0004.
2. **Vector store: pgvector, not Qdrant.** The corpus is small (thousands of chunks, not millions), and one Postgres can hold vectors, the MLflow backend and the answer audit log. Pin pgvector ≥ 0.8.2 (Feb 2026 fix for a buffer overflow in parallel HNSW builds). See ADR 0003.
3. **Don't use LiteLLM or LLM Guard.** LiteLLM had two PyPI supply-chain compromises in 2026 (1.82.7–1.82.8 in March, 1.107.0 in October). LLM Guard was archived in July 2026. Canary traffic goes through Envoy Gateway's HTTPRoute weights (already proven in model-hosting), and guardrails are Presidio plus a small NeMo Guardrails input rail. See ADRs 0006 and 0008.

**Watch items:** Airflow memory (docs ask for ≥ 4 GB for Compose), NeMo Guardrails latency on CPU and telemetry being on by default, Ollama output reproducibility, and the small judge model's agreement with human labels.

## Build vs. reuse
| Custom component | Size (planned) | Job | Existing tools that do this | Industry adoption evidence | Coverage | Verdict | Reason |
|---|---|---|---|---|---|---|---|
| Release manifest + `reproduce` CLI | small (~200 lines) | Pin model digest, prompt version, index version, retriever settings and commit per release; rerun any answer | MLflow 3 LoggedModel + prompt registry (links prompts and params to a model version); Databricks/Unity Catalog lineage; Bedrock has no equivalent for RAG releases | MLflow 45% of the US scan | partial | **WRAP** | Store the release as an MLflow LoggedModel and a Git file; custom code is only the `reproduce` command and the answer→release link in the audit log |
| Evaluation gate | small | Decide whether a candidate release may replace the champion | `mlflow.genai.evaluate` + Ragas metrics; Databricks Agent Evaluation; Bedrock evaluations; Azure AI Foundry evaluations | "LLM evaluation/guardrails" 39% of the US scan | partial: metrics yes, an uncertainty-aware pass/fail rule no | **WRAP** | Metrics from MLflow/Ragas; keep model-signoff's paired-bootstrap decision rule (the project's point) |
| Judge calibration (kappa vs. human labels) | small | Prove the LLM judge can be trusted | MLflow's judge-calibration guidance (method, not a tool); scikit-learn `cohen_kappa_score` | Employer post asks for "measured judge-human agreement" | full for the statistic | **WRAP** | Use scikit-learn for kappa; custom part is only the labelled set and the report |
| Canary signals (groundedness sample, refusal rate, cost/query) → rollback | small | Roll back a bad prompt/index/model release | model-hosting's release-guard (own, JUSTIFIED BUILD); Argo Rollouts analysis; Flagger | Progressive delivery in ~9 of 30 US posts | partial | **JUSTIFIED BUILD** (reuse own guard) | The signals are LLM-specific; stock analysis tools read Prometheus metrics, which the answer service will export, so the guard stays thin |

**Whole project:** managed platforms do this end to end:
- AWS: Bedrock Knowledge Bases + Bedrock Guardrails + Bedrock evaluations.
- Azure: AI Foundry evaluations + Content Safety.
- Databricks: Mosaic AI Agent Evaluation + MLflow 3.
- Google: Gen AI evaluation in the Gemini Enterprise Agent Platform (the renamed Vertex AI).

What this project shows that those don't: the whole release discipline running offline in an air-gapped cluster, with a judge whose agreement with humans is measured and published, and answers that trace back to an exact release.

## Decisions

### 0001 Local model on CPU via Ollama — **KEEP** (model choice **WATCH**)
- **In use:** Ollama v0.40.16 (2026-11-10) · **Licence:** MIT
- **Job it does:** serves the generator, judge and embedding models offline.
- **Model:** Qwen3 4B as default, Qwen3 1.7B as low-memory fallback, Granite 4.1 3B as the alternative; all listed as Apache-2.0 (confirm on the model cards in M1). Embeddings: a small Apache-2.0 embedding model (e.g. Qwen3-Embedding-0.6B, ~1.5 GB per one guide; check).
- **Alternatives today:** llama.cpp server (lighter, more knobs), vLLM CPU backend (closer to production but heavy), Hugging Face TGI.
- **Practitioner view:** 2026 local-LLM guides consistently name Qwen3 4B and Granite as the CPU picks for RAG. Speed figures in those guides are estimates; measure ours.
- **Why this verdict:** simplest offline runtime with pinned model digests, which reproducibility needs.
- **Trigger to revisit:** non-deterministic outputs at temperature 0 with a fixed seed (then try llama.cpp), or memory pressure (then Qwen3 1.7B).
- **Sources:** [Ollama releases](https://github.com/ollama/ollama/releases); [CPU-only local LLMs 2026](https://www.popularai.org/p/best-cpu-only-local-llm-2026); [Best local LLMs for RAG 2026](https://insiderllm.com/guides/best-local-llms-rag/)

### 0002 vLLM / GPU serving — **OUT OF SCOPE**
- **In use:** none here (vLLM v0.34.0, 2026-11-17, Apache-2.0).
- **Why:** no GPU. vLLM is named in 15% of the US posts and 19% of the Taiwan/SG/AU posts, so the README must say "on a GPU this would be vLLM". The GPU numbers belong to plan 01.

### 0003 Vector store: pgvector — **CHANGE from the plan's "Qdrant or pgvector"**
- **Latest:** pgvector 0.8.2 (Feb 2026, fixes a buffer overflow in parallel HNSW builds) · **Licence:** PostgreSQL
- **Alternatives today:** Qdrant (fast payload filtering, quantization), Chroma (prototype), Weaviate (hybrid BM25).
- **Best practice / practitioners:** 2026 write-ups agree: start with pgvector for small corpora (under a few million vectors) unless filtering is heavy.
- **Fit:** one Postgres for vectors, the MLflow backend and the audit log. That matters on 7.5 GB.
- **Trigger to revisit:** multi-tenant filtering or tens of millions of chunks.
- **Sources:** [pgvector vs Qdrant vs Milvus (2026)](https://dev.to/linou518/choosing-the-foundation-for-your-rag-system-pgvector-vs-qdrant-vs-milvus-2026-4i5o); [Vector DB comparison 2026](https://dev.to/jangwook_kim_e31e7291ad98/vector-db-comparison-2026-qdrant-vs-chromadb-vs-pgvector-what-the-benchmarks-actually-show-2m1f)

### 0004 Tracing and LLM observability: MLflow 3 tracing — **CHANGE (drop Langfuse)**
- **Langfuse:** v4.83.0, MIT core, acquired by ClickHouse (Jan 2026; licence unchanged). Self-hosting needs ClickHouse (≥ 2 CPU / 8 GiB), Postgres, Redis and S3.
- **Alternatives today:** MLflow 3 tracing (OpenTelemetry-compatible, already in stack); Arize Phoenix (one container, ELv2 licence); LangSmith (self-hosting is enterprise-only).
- **Practitioner view:** some users find MLflow's trace view harder to read for nested agents than Langfuse's (r/LLMDevs, 2025); fine for a single RAG chain.
- **Why this verdict:** Langfuse's minimum footprint is bigger than the whole laptop budget. MLflow gives tracing, prompts and evaluation in one service.
- **Interview line:** "On a team I'd likely run Langfuse or LangSmith; on 7.5 GB with an air-gap requirement I traced into MLflow, which I already needed for prompts and evaluation."
- **Trigger to revisit:** a cluster with ≥ 16 GB to spare, or multi-agent traces.
- **Sources:** [Langfuse scaling](https://langfuse.com/self-hosting/configuration/scaling); [ClickHouse for self-hosted Langfuse](https://langfuse.com/resources/engineering/clickhouse-for-self-hosted-langfuse); [ClickHouse acquires Langfuse](https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability); [Phoenix vs Langfuse (Arize)](https://arize.com/docs/phoenix/resources/frequently-asked-questions/langfuse-alternative-arize-phoenix-vs-langfuse-key-differences); [Langfuse vs MLflow thread](https://www.reddit.com/r/LLMDevs/comments/1ovuble/langfuse_vs_mlflow/)

### 0005 MLflow 3.18: prompt registry, LoggedModel, GenAI evaluation — **KEEP**
- **Latest:** 3.18.0 (2026-11-04) · Apache-2.0. Same version as model-signoff and model-hosting.
- **Watch point:** the judge API was renamed between doc versions (`custom_prompt_judge` → `make_judge`); write code against 3.18 only.
- **Sources:** [MLflow releases](https://github.com/mlflow/mlflow/releases); [Evaluate prompt versions](https://docs.databricks.com/aws/mlflow3/genai/prompt-version-mgmt/prompt-registry/evaluate-prompts)

### 0006 Canary traffic: Envoy Gateway HTTPRoute weights + own guard — **KEEP** (LiteLLM: **avoid**)
- **Why:** proven in model-hosting (KServe-free canary with automatic rollback). Each release is a separate answer-service Deployment; the route splits traffic.
- **LiteLLM:** two 2026 PyPI compromises (1.82.7/1.82.8 in March via a poisoned Trivy Action; 1.107.0 in October). For a project whose theme is supply-chain trust, a gateway isn't needed for one local model.
- **Sources:** [JFrog: litellm compromised](https://research.jfrog.com/post/litellm-compromised-teampcp/); [BleepingComputer](https://bleepingcomputer.com/news/security/litellm-release-pipeline-hacked-to-distribute-info-stealer-malware)

### 0007 Evaluation: Ragas metrics + MLflow evaluate + own decision rule — **KEEP**; promptfoo **WATCH**
- **Ragas:** v0.4.4 (2026-11-14), Apache-2.0. The only one of the three with purpose-built retrieval metrics (context recall/precision, faithfulness).
- **promptfoo:** MIT, active; strong for red-team cases but adds a Node toolchain. Use only in M5 if a Python route (pytest cases) proves weak. DeepEval is the pytest-native alternative.
- **Judge calibration:** about 100 human-labelled items. Report Cohen's kappa together with accuracy, precision and recall, because raw agreement overstates quality (2026 papers report a 33–41 point gap). **Limitation:** there is one labeller, so human-human agreement can't be measured; the README must say so.
- **Sources:** [MLflow: LLM judge calibration](https://mlflow.org/articles/llm-judge-calibration/); [Agreement metrics for LLM-as-judge (arXiv 2606.00093)](https://arxiv.org/html/2606.00093v1); [Judge's Verdict (arXiv 2510.09738)](https://arxiv.org/html/2510.09738v1); [Ragas releases](https://github.com/explodinggradients/ragas/releases)

### 0008 Guardrails: Presidio + NeMo Guardrails input rail — **KEEP** Presidio, **WATCH** NeMo
- **Presidio:** 2.2.366 (2026-10-27), MIT. Handles PII; it doesn't handle prompt injection.
- **NeMo Guardrails:** v0.25.0 (2026-11-19), Apache-2.0. Each classifying rail is an LLM call (200–500 ms per turn reported, more on CPU), and telemetry is **on by default**, which must be disabled for the air-gapped mode.
- **LLM Guard:** archived July 2026, so don't adopt it.
- **Trigger to revisit:** if the input rail adds more than ~1 s on CPU, replace it with a small injection classifier and keep NeMo out.
- **Sources:** [Guardrails comparison 2026](https://llmarmor-website.pages.dev/blog/open-source-llm-guardrails-comparison/); [Production guardrails compared](https://blog.premai.io/production-llm-guardrails-nemo-guardrails-ai-llama-guard-compared)

### 0009 Index builds with Airflow 3.4 — **WATCH**
- **Latest:** 3.4.0 (2026-11-06), Apache-2.0. Named in 30% of the US posts and in none of the existing projects.
- **Concern:** Airflow's own Compose guide asks for at least 4 GB (ideally 8 GB) of Docker memory. With a 4B model loaded, that doesn't fit at the same time.
- **Plan:** LocalExecutor, Airflow scaled to zero except while an index build runs. Measure peak memory in M1.
- **Alternatives:** Argo Workflows (already proven in model-signoff and much lighter), Dagster, Prefect.
- **Trigger to change:** if Airflow plus the model doesn't fit, build indexes with Argo Workflows and keep an Airflow DAG file as a documented port.
- **Sources:** [Airflow: Running in Docker](https://airflow.apache.org/docs/apache-airflow/stable/howto/docker-compose/); [Airflow Helm chart](https://airflow.apache.org/docs/helm-chart/stable/)

### 0010 Delivery: releases as Git files, applied by Argo CD — **KEEP**
- Reuses model-signoff's promotion-by-pull-request pattern: review is the approval, and history is the audit trail.

### 0011 Air-gapped packaging: Zarf — **KEEP**
- **Latest:** v1.0.1 (2026-11-12), Apache-2.0, OpenSSF sandbox, on the Thoughtworks Radar. Bundles images, charts and files into one signed package, and its agent rewrites image references inside the cluster.
- **Alternative:** Hauler (Rancher Government), which focuses on registry mirroring. No head-to-head comparison was found.
- **Sources:** [Zarf releases](https://github.com/zarf-dev/zarf/releases); [Why Zarf wins](https://jorijn.com/en/blog/zarf-airgapped-kubernetes-delivery/); [SEI: Kubernetes in the air gap](https://www.sei.cmu.edu/library/kubernetes-k8s-in-the-air-gap/)

### 0012 Supply chain: cosign + Kyverno — **KEEP**
- Reused from fintech-payment-platform; versions follow that repo's revalidation.

### 0013 Dataset: openFDA drug labels — **KEEP**
- **Licence:** CC0 1.0 per openFDA ("unless otherwise noted"). The one stated exception is GMDN device-nomenclature content, which needs its own licence for AI training. Drug labels are not GMDN content, but the README must note the exception.
- **Plan:** pin a fixed snapshot (a few hundred labels), store its SHA-256, and keep it in the repo or Zarf package so the air-gapped build needs no network.
- **Known flaws:** label text is long and repetitive (many generics share text), so deduplicate before indexing, and the golden questions must avoid near-duplicates leaking between eval and index.
- **Sources:** [openFDA licence](https://open.fda.gov/license); [Drug label API](https://open.fda.gov/apis/drug/label/)

## Gaps
- No primary benchmark for Ragas vs DeepEval vs promptfoo metric accuracy; the sources are blog comparisons.
- Model speed and memory figures come from guides, not measurements. They'll be measured in M1.
- No Zarf vs Hauler head-to-head found.
- MLflow 3.18 docs weren't fetched directly (WebFetch unavailable this session); the API details come from the Databricks docs. Verify against 3.18 when coding.
- The second LiteLLM incident (1.107.0, Oct 2026) is reported by fewer sources than the March one.
