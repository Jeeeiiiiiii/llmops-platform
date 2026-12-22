"""HTTP answer service for one release (RAG_RELEASE). One Deployment per release; the gateway splits traffic."""
import os

import mlflow
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from . import config, release
from .answer import Answerer

settings = config.load()
rel = release.find(settings.releases_dir, os.environ["RAG_RELEASE"])
mlflow.set_tracking_uri(settings.mlflow_uri)
mlflow.set_experiment("rag-answers")
answerer = Answerer(settings, rel)

ANSWERS = Counter("rag_answers_total", "Answers served", ["release", "refused"])
SECONDS = Histogram("rag_answer_seconds", "End-to-end answer time", ["release"],
                    buckets=(0.5, 1, 2, 4, 8, 15, 30, 60, 120))
TOKENS = Counter("rag_tokens_total", "Tokens processed", ["release", "kind"])

app = FastAPI(title="rag-answer")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.on_event("startup")
def check_pins() -> None:
    answerer.verify_pins()


@app.get("/healthz")
def healthz():
    return {"release": rel.release, "index_version": rel.index_version, "prompt_sha": rel.prompt_sha}


@app.post("/answer")
def answer(q: Question, response: Response):
    with SECONDS.labels(rel.release).time():
        try:
            a = answerer.answer(q.question)
        except Exception as e:  # surface a clean error; the trace has the detail
            raise HTTPException(status_code=502, detail=f"answer failed: {type(e).__name__}") from e
    ANSWERS.labels(rel.release, str(a.refused).lower()).inc()
    TOKENS.labels(rel.release, "prompt").inc(a.prompt_tokens)
    TOKENS.labels(rel.release, "output").inc(a.output_tokens)
    response.headers["X-Release"] = rel.release
    return {"answer_id": a.answer_id, "answer": a.text, "refused": a.refused, "citations": a.citations,
            "release": a.release_id, "index_version": a.index_version, "trace_id": a.trace_id}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
