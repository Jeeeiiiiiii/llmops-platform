"""Answer one question under one release: retrieve, prompt, generate. Traced to MLflow, logged to the audit table."""
from dataclasses import dataclass, field

import mlflow

from . import store
from .config import Settings
from .llm import Ollama
from .release import Release

REFUSAL = "I can't answer that from the label excerpts I have."


@dataclass
class Answer:
    text: str
    refused: bool
    citations: list[dict]
    release_id: str
    index_version: str
    prompt_sha: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    trace_id: str | None = None
    answer_id: str | None = None
    contexts: list[str] = field(default_factory=list)


class Answerer:
    def __init__(self, settings: Settings, rel: Release):
        self.settings, self.rel = settings, rel
        self.ollama = Ollama(settings.ollama_url)

    def verify_pins(self) -> None:
        """Refuse to serve if the models on this host aren't the ones the release was approved with."""
        for model, pinned in ((self.rel.generator_model, self.rel.generator_digest),
                              (self.rel.embed_model, self.rel.embed_digest)):
            actual = self.ollama.digest(model)
            if not pinned or actual != pinned:
                raise RuntimeError(f"{model}: digest {actual[:12]} != release pin {pinned[:12] or '(none)'}")

    @mlflow.trace(name="retrieve", span_type="RETRIEVER")
    def retrieve(self, conn, question: str) -> list[dict]:
        vec = self.ollama.embed(self.rel.embed_model, [self.rel.embed_query_prefix + question])[0]
        hits = store.search(conn, self.rel.index_version, vec, self.rel.top_k)
        return [h for h in hits if h["distance"] <= self.rel.max_distance]

    @mlflow.trace(name="generate", span_type="LLM")
    def generate(self, prompt: str):
        return self.ollama.generate(self.rel.generator_model, prompt,
                                    seed=self.rel.seed, temperature=self.rel.temperature)

    @mlflow.trace(name="answer", span_type="CHAIN")
    def answer(self, question: str, log: bool = True) -> Answer:
        mlflow.update_current_trace(tags={"release": self.rel.release, "index_version": self.rel.index_version,
                                          "prompt_sha": self.rel.prompt_sha})
        with store.connect(self.settings.pg_dsn) as conn:
            hits = self.retrieve(conn, question)
            base = dict(release_id=self.rel.release, index_version=self.rel.index_version, prompt_sha=self.rel.prompt_sha)
            if not hits:
                # Nothing relevant retrieved: refuse without asking the model, which would only guess.
                out = Answer(REFUSAL, True, [], **base)
            else:
                context = "\n\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
                gen = self.generate(self.rel.prompt_template.format(context=context, question=question))
                refused = gen.text.strip().startswith(REFUSAL[:25])
                out = Answer(gen.text, refused,
                             [{"n": i + 1, "chunk_id": h["chunk_id"], "label_id": h["label_id"], "drug": h["generic_name"],
                               "section": h["section"], "distance": round(float(h["distance"]), 4)} for i, h in enumerate(hits)],
                             prompt_tokens=gen.prompt_tokens, output_tokens=gen.output_tokens, seconds=gen.seconds,
                             contexts=[h["text"] for h in hits], **base)
            out.trace_id = mlflow.get_current_active_span().trace_id if mlflow.get_current_active_span() else None
            if log:
                out.answer_id = store.log_answer(
                    conn, release_id=out.release_id, index_version=out.index_version, prompt_sha=out.prompt_sha,
                    question=question, answer=out.text, citations=out.citations, refused=out.refused,
                    prompt_tokens=out.prompt_tokens, output_tokens=out.output_tokens, seconds=out.seconds,
                    trace_id=out.trace_id)
        return out
