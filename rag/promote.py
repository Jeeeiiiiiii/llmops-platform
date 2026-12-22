"""Apply promotions/rag.yaml: the reviewed file says which release should be live.

Refused (nothing changes) when:
  - the file names no approver;
  - there is no gate report for the candidate against the current champion;
  - the gate failed, or went to review on a metric the file doesn't acknowledge;
  - the gate report is stale: the candidate's index or prompt changed after it was evaluated.
On success the live release moves and the evidence the decision rested on is stored with it.
"""
import hashlib
import json

import yaml

from . import release, store
from .config import REPO_ROOT, Settings

PROMOTIONS = REPO_ROOT / "promotions" / "rag.yaml"


def check(want: dict, current: str | None, rel: release.Release, report: dict | None) -> str | None:
    """Pure: the reason to refuse this promotion, or None to allow it."""
    target, approver = want["champion"], (want.get("approved_by") or "").strip()
    if not approver:
        return f"names no approver for {target}"
    if current is None or current == target:
        return None  # the first release has nothing to be compared with
    if report is None:
        return f"no gate report for {target} vs {current}; run: python -m rag gate --candidate {target}"
    if (report["candidate_index"], report["candidate_prompt"]) != (rel.index_version, rel.prompt_sha):
        return f"{target} changed after it was evaluated; evaluate and gate it again"
    if report["outcome"] == "fail":
        failed = [m["metric"] for m in report["metrics"] if m["outcome"] == "fail"]
        return f"{target} failed the gate on {', '.join(failed)}"
    acknowledged = set(want.get("acknowledged") or [])
    unacked = [m["metric"] for m in report["metrics"] if m["outcome"] == "review" and m["metric"] not in acknowledged]
    if unacked:
        return f"review needed on {', '.join(unacked)}; list them under acknowledged to accept"
    return None


def promote(settings: Settings, path=PROMOTIONS) -> tuple[bool, str]:
    want = yaml.safe_load(path.read_text(encoding="utf-8"))
    target = want["champion"]
    rel = release.find(settings.releases_dir, target)
    with store.connect(settings.pg_dsn) as conn:
        current = store.current_champion(conn)
        if current == target:
            return True, f"{target} is already live"
        report_path = REPO_ROOT / "docs" / "results" / f"gate-{target}-vs-{current}.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if current and report_path.exists() else None
        reason = check(want, current, rel, report)
        if reason:
            return False, f"refused: {reason}. {current or 'nothing'} stays live."
        evidence = {"release": target, "previous": current, "approved_by": want["approved_by"],
                    "release_file_sha256": hashlib.sha256(rel.path.read_bytes()).hexdigest(),
                    "index_version": rel.index_version, "prompt_sha": rel.prompt_sha}
        if report is not None:
            evidence |= {"gate_outcome": report["outcome"], "acknowledged": sorted(want.get("acknowledged") or []),
                         "gate_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest()}
        store.record_promotion(conn, target, current, want["approved_by"], evidence)
    return True, f"promoted {target} (was {current}), approved by {want['approved_by']}"
