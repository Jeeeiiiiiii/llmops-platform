"""Regulated RAG release platform."""
import os

# MLflow prints agent hints to stdout on import in 3.x; keep CLI output clean.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
