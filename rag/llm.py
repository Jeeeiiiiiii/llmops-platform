"""Small Ollama client: embeddings, generation, and the exact model digest for release manifests."""
from dataclasses import dataclass

import httpx


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float


class Ollama:
    def __init__(self, url: str, timeout: float = 300.0):
        self._http = httpx.Client(base_url=url, timeout=timeout)

    def digest(self, model: str) -> str:
        """Content digest of the local model; a tag like qwen3:4b can move, the digest can't."""
        for m in self._http.get("/api/tags").raise_for_status().json()["models"]:
            if m["name"] == model or m["model"] == model:
                return m["digest"]
        raise LookupError(f"model {model} is not pulled into Ollama")

    def embed(self, model: str, texts: list[str], attempts: int = 3) -> list[list[float]]:
        # A batch normally takes seconds. Ollama occasionally hangs on one; retry rather than lose the build.
        for attempt in range(1, attempts + 1):
            try:
                r = self._http.post("/api/embed", json={"model": model, "input": texts, "truncate": True},
                                    timeout=120.0)
                return r.raise_for_status().json()["embeddings"]
            except httpx.TimeoutException:
                if attempt == attempts:
                    raise

    def generate(self, model: str, prompt: str, *, seed: int, temperature: float,
                 num_ctx: int = 4096, max_tokens: int = 400) -> Generation:
        r = self._http.post("/api/generate", json={
            "model": model, "prompt": prompt, "stream": False, "think": False,
            "options": {"seed": seed, "temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens},
        })
        body = r.raise_for_status().json()
        return Generation(
            text=body["response"].strip(),
            prompt_tokens=body.get("prompt_eval_count", 0),
            output_tokens=body.get("eval_count", 0),
            seconds=body.get("total_duration", 0) / 1e9,
        )
