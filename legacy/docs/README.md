# Architecture diagrams

Four interactive diagrams of this repository, generated from the code at revision
`5f92799f`. Open any `.html` file in a browser.

Each page has guided views in the top bar that walk one thread through the diagram,
plus a light/dark toggle, search, pan/zoom, and PNG/SVG export. On the runtime diagram
every box carries a `SRC` badge linking to the exact lines on GitHub that back it.

| File | Type | What it answers |
|---|---|---|
| `01-runtime.html` | architecture | What is running, and which parts are services versus imported modules |
| `02-chat-request.html` | sequence | What happens between a question and an answer, including every failure code |
| `03-rag-ingestion.html` | data flow | How documents become vectors, and what has to stay in sync |
| `04-release-pipeline.html` | workflow | How a change ships, and what a prompt edit triggers that a code change does not |

## 01. Runtime

The gateway does the work rather than routing it. Authentication, rate limiting, both
guardrail passes, retrieval, template rendering and generation all happen inside one
request handler. The two guardrail boxes are drawn as components because they are worth
seeing, but they are imported Python modules, not services, so they cannot be scaled,
deployed or failed over apart from the gateway.

Retrieval is the one hop allowed to fail silently. If the retriever errors, the gateway
catches it, substitutes an empty context, and asks the model anyway.

## 02. One chat request

The cheap checks run first. The API key, the rate-limit window and input validation all
complete before the platform spends a GPU second, so a blocked prompt costs a 400 and
nothing else.

Every failure the caller can see is on this diagram: 401 for a bad key, 429 over the
window, 400 for a guardrail block, 502 for a model error, 504 for a timeout.

## 03. RAG ingestion

Three pipeline steps run the same container image with different entry commands and pass
work through a shared 20Gi volume. Re-running is safe by construction: point ids are
derived from chunk ids, and document ids are content hashes, so an unchanged file lands
on the same rows.

Ingestion and the retriever have to use the same embedding model, and nothing in the
code checks that they do. The collection keeps the vector width of whichever run created
it, so swapping models needs a new collection rather than a changed environment
variable.

## 04. Release and prompt canary

Two paths share one pipeline. Every build gets images, a Helm deploy and an evaluation
gate that fails on a 5% drop against a saved baseline. Only a change under
`prompt_templates/` opens the canary path, and that path holds the only thing in either
repository that reverts itself: a canary above a 5% error rate deletes its own
VirtualService, and traffic falls back to v1.

## What the diagrams surfaced

- The eval gate runs after the Helm deploy, so a quality regression is already serving
  traffic by the time the build turns red.
- The retriever's own runner defaults to port 8080, which is the port the gateway
  listens on and the port the gateway expects to reach it at.
- Rate limiting lives in one process's memory, so the effective limit multiplies by the
  number of gateway replicas.
- A guardrail block on the output does not fail the request. The answer is replaced with
  a fixed refusal and returned as a normal 200.
