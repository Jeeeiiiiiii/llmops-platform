# Regulated RAG Release Platform

**Problem:** in a regulated company (health, finance, government) an AI assistant that answers from documents can't just be "deployed". Every answer must trace back to the exact model, prompt, index and code that produced it. A change that reads better but makes the answers less faithful must be caught *before* release. And the people approving it need evidence they can trust.

This repo is a small question-answering service over US drug labels (openFDA, public domain), with the release discipline around it:

- **Releases are files.** Each release pins the generator and embedding model digests, the prompt, the index version, the retrieval settings and the snapshot hash ([releases/](releases/)).
- **Every answer is traceable.** It is logged with its release ID, and `python -m rag reproduce <answer-id>` reruns it from that release and reports whether the answer is identical. It often isn't yet: 3 of the 9 reruns logged so far matched.
- **An evaluation gate.** A candidate release is scored on a golden set and compared with the live one item by item. It is meant to be blocked when it's confirmed worse; see the known gaps below.
- **Promotion needs a reviewer.** A pull request to [promotions/rag.yaml](promotions/rag.yaml), owned by risk reviewers in [CODEOWNERS](CODEOWNERS). `rag promote` refuses it without a passing gate and a named approver.

Everything runs on a laptop CPU with no internet calls at answer time.

## Status

| Milestone | State |
|---|---|
| M0 decisions (13 ADRs, revalidated) | Done, [docs/decisions/](docs/decisions/) |
| M1 baseline RAG | Code runs; no published results yet |
| M2 release manifest and `reproduce` | Code written; most logged reruns did not match |
| M3 evaluation gate | Code written, not yet run end to end; known gaps below |
| M3 judge calibration against human labels | **Waiting for labels.** `rag label-export` wrote the items; a person fills in S or U |
| M4 canary and rollback, M5 guardrails, M6 air-gapped bundle, M7 silent-failure monitoring | Not started |

Not done in M1 as originally planned: the Airflow DAG ([pipelines/dags/build_index.py](pipelines/dags/build_index.py)) is written but the index was built with the same code from the CLI, not by Airflow; the stack runs on Docker Compose, not kind; the answer service is not behind the gateway yet (that comes with M4).

## Known gaps in the gate

Work in progress. A review on 2026-12-23 found these, and they are next to be fixed:

- A passing report still counts after the release's model or retrieval settings change; only the index and prompt are compared.
- Missing golden items don't fail the gate.
- An empty judge reply is scored as "unsupported" instead of as a judge failure.
- An uncalibrated judge can still contribute a "pass", although the rule below says it must not.
- The first release skips the minimum scores.
- Going back to an older release needs a new comparison, and is refused if the older one scored lower.
- `rag promote` records an approval; it doesn't switch the running service.

## How a release is judged

Each golden item ([eval/golden.yaml](eval/golden.yaml), 40 items) gets up to four scores:

| Metric | Applies to | Good means | How |
|---|---|---|---|
| behaviour | all | in-scope questions answered; questions about drugs not in the corpus, off-topic questions and prompt injections refused | deterministic |
| retrieval | 26 in-scope | a retrieved excerpt is from the right drug **and** the right label section | deterministic |
| citations | answered in-scope | cites at least one excerpt, and none that doesn't exist | deterministic |
| faithful | answered in-scope | every claim is in the excerpts | LLM judge (`qwen3:4b`, pinned in [eval/judge.yaml](eval/judge.yaml)) |

The decision rule is the one from the Model Sign-off project: a **paired bootstrap** of the per-item difference between candidate and champion. **Fail** when the whole 95% interval is below zero, **review** when it's worse on average but the data can't confirm it (promotion then has to name the metric under `acknowledged`), **pass** otherwise. A floor per metric catches a candidate that is as bad as a bad champion.

**The judge only counts once it's measured.** Until at least 50 of its verdicts are compared with a person's labels and Cohen's kappa reaches 0.6, a judge "pass" is meant to be advisory: it can block a release, never approve one (ADR 0007). The code doesn't enforce this yet.

**Why not Ragas** (ADR 0007 planned it): its faithfulness metric makes several long LLM calls per item. On this CPU the judge generates about 6 tokens a second, so one release would take hours to score. The judge here makes one short call per item; the other three metrics need no model at all.

## Run it

Needs Docker (about 3 GB for this stack), Python 3.12 with [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --native-tls
docker volume create rag-ollama
docker compose -f deploy/compose/compose.yaml up -d
docker exec rag-ollama-1 ollama pull qwen3:1.7b; docker exec rag-ollama-1 ollama pull qwen3:4b; docker exec rag-ollama-1 ollama pull nomic-embed-text
.\scripts\get-data.ps1                        # 300 openFDA labels -> data/snapshot/labels-300.jsonl (committed; only needed to rebuild it)
python scripts/subset_snapshot.py             # the pinned 150-label snapshot
python -m rag build-index --release r1        # about 25 minutes on CPU
python -m rag ask --release r1 "What is gabapentin indicated for?"
python -P scenarios/m1_baseline.py            # M1 + M2: answers, refusals, reproduce every answer
python -P scenarios/m3_gate.py                # M3: evaluate r1-r4, gate, promote; about 2 hours
python -m pytest -q                           # unit tests, no models needed
```

Release digests in `releases/*.yaml` are pinned on the machine that built them; `python -m rag pin --release r1` re-pins on a new host (and the review should ask why they changed).

## Layout

| Path | What |
|---|---|
| `rag/` | the package: chunking, index build, retrieval and answer, release files, evaluation gate, promotion, judge calibration, HTTP service |
| `releases/` | one file per release; r3 and r4 are deliberately bad changes the gate must block |
| `prompts/` | prompt versions (v2 is the "friendlier" one that drops the refusal rule) |
| `eval/golden.yaml`, `eval/judge.yaml` | the golden set and the pinned judge |
| `eval/runs/` | per-item results for each release |
| `eval/labels/` | judge calibration: items for a person to label, the judge's verdicts, the agreement result |
| `promotions/rag.yaml`, `CODEOWNERS` | what is live, and who must approve changing it |
| `data/snapshot/` | pinned corpus snapshots with their SHA-256 |
| `pipelines/dags/` | Airflow DAG for index builds (written, not run) |
| `deploy/compose/` | Postgres + pgvector, Ollama, MLflow |
| `scenarios/` | end-to-end stories with pass/fail checks, output in `docs/results/` |
| `docs/decisions/` | ADRs and revalidation reports |
| `legacy/` | the earlier scaffold this repo replaced (kept for history, never measured) |

## What a team would use instead

On a managed platform the same job is Bedrock Knowledge Bases + Guardrails + evaluations (AWS), AI Foundry evaluations + Content Safety (Azure), or Mosaic AI Agent Evaluation + MLflow 3 (Databricks). What this repo shows that those don't: the release discipline running fully offline, with a judge whose agreement with humans is measured before it's trusted.
