"""Airflow DAG: build the index version a release file asks for.

Triggered with a release name (conf {"release": "r2"}) when a release PR changes the index inputs
(snapshot, chunking or embedding model). Idempotent: an existing index version is skipped, so
reruns are safe. Airflow only orchestrates; the build logic is rag.index.build, the same code
the CLI runs, so a laptop build and a pipeline build produce the same index version.
"""
import pendulum
from airflow.sdk import dag, task


@dag(schedule=None, start_date=pendulum.datetime(2026, 11, 1, tz="UTC"), catchup=False,
     params={"release": "r1"}, tags=["rag", "index"])
def build_index():
    @task
    def check_snapshot(params=None) -> str:
        from rag import config, index, release
        settings = config.load()
        rel = release.find(settings.releases_dir, params["release"])
        actual = index.snapshot_sha(index.snapshot_path(settings, rel))
        if actual != rel.snapshot_sha:
            raise ValueError(f"snapshot {actual[:12]} != release pin {rel.snapshot_sha[:12]}")
        return rel.release

    @task
    def build(release_name: str) -> dict:
        from rag import config, index, release
        settings = config.load()
        return index.build(settings, release.find(settings.releases_dir, release_name))

    @task
    def record_in_mlflow(result: dict, params=None) -> None:
        import mlflow
        from rag import config
        mlflow.set_tracking_uri(config.load().mlflow_uri)
        mlflow.set_experiment("rag-index-builds")
        with mlflow.start_run(run_name=result["version"]):
            mlflow.set_tags({"index_version": result["version"], "release": params["release"]})
            mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})

    record_in_mlflow(build(check_snapshot()))


build_index()
