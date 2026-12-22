"""Settings from environment variables, with defaults for the local Compose stack."""
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    pg_dsn: str
    ollama_url: str
    mlflow_uri: str
    snapshot: Path
    releases_dir: Path


def load() -> Settings:
    return Settings(
        pg_dsn=os.environ.get("RAG_PG_DSN", "postgresql://rag:rag@localhost:5433/rag"),
        ollama_url=os.environ.get("RAG_OLLAMA_URL", "http://localhost:11434"),
        mlflow_uri=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5050"),
        snapshot=Path(os.environ.get("RAG_SNAPSHOT", REPO_ROOT / "data" / "snapshot" / "labels.jsonl")),
        releases_dir=Path(os.environ.get("RAG_RELEASES_DIR", REPO_ROOT / "releases")),
    )
