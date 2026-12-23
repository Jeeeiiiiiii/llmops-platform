"""A release pins everything that decides an answer. One YAML file per release, reviewed in Git."""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .config import REPO_ROOT


@dataclass(frozen=True)
class Release:
    release: str
    generator_model: str
    generator_digest: str
    seed: int
    temperature: float
    embed_model: str
    embed_digest: str
    embed_query_prefix: str
    embed_doc_prefix: str
    prompt_file: str
    snapshot_sha: str
    snapshot_file: str
    chunk_size: int
    overlap: int
    top_k: int
    max_distance: float
    path: Path

    @property
    def index_version(self) -> str:
        """Same snapshot + chunking + embedding model digest => same index. Anything else => a new one."""
        key = f"{self.snapshot_sha}|{self.chunk_size}|{self.overlap}|{self.embed_digest}"
        if self.embed_doc_prefix:  # added later; kept out of the key when empty so old versions keep their id
            key += f"|{self.embed_doc_prefix}"
        return "idx-" + hashlib.sha256(key.encode()).hexdigest()[:12]

    @property
    def prompt_template(self) -> str:
        return (REPO_ROOT / self.prompt_file).read_text(encoding="utf-8")

    @property
    def prompt_sha(self) -> str:
        return hashlib.sha256(self.prompt_template.encode()).hexdigest()[:12]

    @property
    def fingerprint(self) -> str:
        """Hash of everything that decides an answer: every setting in the file plus the prompt's text.
        Evidence is tied to this, so a test result can't approve a release that changed afterwards."""
        d = {k: v for k, v in asdict(self).items() if k != "path"}
        d["prompt_text"] = self.prompt_template
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def load(path: Path) -> Release:
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Release(
        release=d["release"],
        generator_model=d["generator"]["model"], generator_digest=d["generator"].get("digest", ""),
        seed=int(d["generator"]["seed"]), temperature=float(d["generator"]["temperature"]),
        embed_model=d["embedding"]["model"], embed_digest=d["embedding"].get("digest", ""),
        # Some embedding models are trained with task prefixes (nomic: "search_query: " /
        # "search_document: "). They belong to the release, because they change the vectors.
        embed_query_prefix=d["embedding"].get("query_prefix", ""),
        embed_doc_prefix=d["embedding"].get("document_prefix", ""),
        prompt_file=d["prompt"]["file"],
        snapshot_sha=d["index"]["snapshot_sha256"],
        snapshot_file=d["index"].get("snapshot_file", "data/snapshot/labels.jsonl"),
        chunk_size=int(d["index"]["chunk_size"]), overlap=int(d["index"]["overlap"]),
        top_k=int(d["retrieval"]["top_k"]), max_distance=float(d["retrieval"]["max_distance"]),
        path=path,
    )


def find(releases_dir: Path, name: str) -> Release:
    path = releases_dir / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no release file {path}")
    return load(path)


def pin_digests(path: Path, generator_digest: str, embed_digest: str) -> None:
    """Write the resolved model digests into the release file (done once, before review)."""
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    d["generator"]["digest"] = generator_digest
    d["embedding"]["digest"] = embed_digest
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
