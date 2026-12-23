"""Apply promotions/rag.yaml: the reviewed file says which release should be live.

Refused (nothing changes) when:
  - the file names no approver;
  - there is no gate report for the candidate against the current champion (the first release needs one
    too: it has no champion, but it must clear the floors);
  - the report is stale: either release, the golden set or the judge changed after it was written;
  - the gate failed, was invalid or inconclusive, or went to review on a metric the file doesn't acknowledge.
On success the live release moves and the evidence the decision rested on is stored with it.
"""
import hashlib
import json

import yaml

from . import evaluate, release, store
from .config import REPO_ROOT, Settings

PROMOTIONS = REPO_ROOT / "promotions" / "rag.yaml"


def check(want: dict, current: str | None, rel: release.Release, report: dict | None,
          current_rel: release.Release | None = None) -> str | None:
    """Pure: the reason to refuse this promotion, or None to allow it."""
    target, approver = want["champion"], (want.get("approved_by") or "").strip()
    if not approver:
        return f"names no approver for {target}"
    if current == target:
        return None
    if report is None:
        return f"no gate report for {target} vs {current or 'none'}; run: python -m rag gate --candidate {target}"
    if (report.get("candidate"), report.get("champion")) != (target, current):
        return f"the gate report is for {report.get('candidate')} vs {report.get('champion')}, not {target} vs {current}"
    if report.get("candidate_sha") != rel.fingerprint:
        return f"{target} changed after it was evaluated; evaluate and gate it again"
    if current is not None and (current_rel is None or report.get("champion_sha") != current_rel.fingerprint):
        return f"{current} changed after {target} was compared with it; evaluate and gate again"
    if (report.get("golden_sha"), report.get("judge_sha")) != (evaluate.golden_sha(evaluate.load_golden()), evaluate.judge_sha()):
        return "the golden set or the judge changed after the gate ran; evaluate and gate again"
    if report["outcome"] == "fail":
        failed = [m["metric"] for m in report["metrics"] if m["outcome"] == "fail"]
        return f"{target} failed the gate on {', '.join(failed)}"
    if report["outcome"] not in ("pass", "review"):  # invalid, inconclusive or unknown: nothing to acknowledge
        return f"the gate could not decide on {target} ({report['outcome']}); evaluate and gate it again"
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
        report_path = REPO_ROOT / "docs" / "results" / f"{evaluate.report_name(target, current)}.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
        current_rel = release.find(settings.releases_dir, current) if current else None
        reason = check(want, current, rel, report, current_rel)
        if reason:
            return False, f"refused: {reason}. {current or 'nothing'} stays live."
        evidence = {"release": target, "previous": current, "approved_by": want["approved_by"],
                    "release_file_sha256": hashlib.sha256(rel.path.read_bytes()).hexdigest(),
                    "release_sha": rel.fingerprint, "index_version": rel.index_version, "prompt_sha": rel.prompt_sha}
        if report is not None:
            evidence |= {"gate_outcome": report["outcome"], "acknowledged": sorted(want.get("acknowledged") or []),
                         "gate_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest()}
        store.record_promotion(conn, target, current, want["approved_by"], evidence)
    # Approval only: the running service picks its release at startup (RAG_RELEASE) and isn't switched here.
    return True, f"approved {target} (was {current}), by {want['approved_by']}; redeploy the service to serve it"
