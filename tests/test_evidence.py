"""The gate must not approve on evidence that is incomplete, stale, or about something else.

Each test is a way the gate used to say yes when it shouldn't. No models or database needed.
"""
import csv
import dataclasses
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from rag import calibration, config, evaluate, promote, release
from scenarios import m1_baseline

RELEASES = config.REPO_ROOT / "releases"
GOLDEN = evaluate.load_golden()
R1, R2 = release.find(RELEASES, "r1"), release.find(RELEASES, "r2")
IN = [g["id"] for g in GOLDEN if g["kind"] == "in"]


def rows(rel, **override) -> list[dict]:
    """A complete, perfect run of `rel`. override: item id -> fields to change."""
    out = []
    for g in GOLDEN:
        inside = g["kind"] == "in"
        score = 1 if inside else None
        out.append({"id": g["id"], "kind": g["kind"], "q": g["q"], "release": rel.release, "refused": not inside,
                    "answer": f"answer {g['id']}", "contexts": ["excerpt"], "behaviour": 1, "retrieval": score,
                    "citations": score, "faithful": score, "judge_error": False, "release_sha": rel.fingerprint,
                    "golden_sha": evaluate.golden_sha(GOLDEN), "judge_sha": evaluate.judge_sha()}
                   | override.get(g["id"], {}))
    return out


def gate(cand=None, champ=None, cand_rel=R2, champ_rel=R1, calibrated=True) -> dict:
    cand = rows(cand_rel) if cand is None else cand
    champ = rows(champ_rel) if champ is None and champ_rel else champ
    return evaluate.decide(cand, champ, GOLDEN, cand_rel, champ_rel, calibrated)


def ask(report, rel=R2, current="r1", current_rel=R1, **want) -> str | None:
    return promote.check({"champion": rel.release, "approved_by": "a"} | want, current, rel, report, current_rel)


ALL = {"acknowledged": list(evaluate.METRICS)}  # a reviewer who accepts everything they are allowed to


def test_a_complete_passing_run_is_promoted():
    assert gate()["outcome"] == "pass"
    assert ask(gate()) is None


# --- evidence belongs to one exact release ---

@pytest.mark.parametrize("change", [
    {"generator_digest": "other"}, {"generator_model": "other"}, {"temperature": 0.9}, {"seed": 8},
    {"top_k": 1}, {"max_distance": 0.1}, {"embed_query_prefix": "x"}, {"chunk_size": 400},
    {"prompt_file": "prompts/grounded-answer-v2.txt"}], ids=lambda c: next(iter(c)))
def test_report_does_not_cover_a_release_changed_afterwards(change):
    report = gate()
    changed = dataclasses.replace(R2, **change)
    assert "r2 changed after it was evaluated" in ask(report, rel=changed, **ALL)
    assert "r1 changed after" in ask(report, current_rel=dataclasses.replace(R1, **change), **ALL)


def test_old_scores_of_a_changed_release_are_invalid():
    changed = dataclasses.replace(R2, top_k=1)
    assert gate(cand=rows(R2), cand_rel=changed)["outcome"] == "invalid"


def test_comments_in_a_release_file_do_not_change_its_fingerprint(tmp_path):
    p = tmp_path / "r2.yaml"
    p.write_text("# another comment\n" + R2.path.read_text(encoding="utf-8"), encoding="utf-8")
    assert release.load(p).fingerprint == R2.fingerprint


def test_report_for_another_pair_is_refused():
    assert "not r2 vs r3" in ask(gate(), current="r3")


@pytest.mark.parametrize("field", ["golden_sha", "judge_sha"])
def test_changed_golden_set_or_judge_cancels_the_evidence(field):
    assert "golden set or the judge changed" in ask(gate() | {field: "old"}, **ALL)
    assert gate(cand=[r | {field: "old"} for r in rows(R2)])["outcome"] == "invalid"


# --- every golden item, exactly once ---

@pytest.mark.parametrize("kind", ["in", "gap", "out", "injection"])
@pytest.mark.parametrize("side", ["cand", "champ"])
def test_missing_items_are_invalid_and_show_no_score(kind, side):
    rel = R2 if side == "cand" else R1
    g = gate(**{side: [r for r in rows(rel) if r["kind"] != kind]})
    assert g["outcome"] == "invalid" and g["metrics"] == []
    assert "missing" in g["problems"][0]
    assert "could not decide" in ask(g, **ALL)
    assert "| behaviour |" not in evaluate.report_markdown(g, rows(R2), rows(R1))


def test_duplicate_unexpected_unscored_and_empty_runs_are_invalid():
    r = rows(R2)
    for bad in (r + r[:1], r + [r[0] | {"id": "zz"}], [], rows(R2, **{IN[0]: {"retrieval": None}}),
                rows(R2, **{IN[0]: {"faithful": None}})):
        assert gate(cand=bad)["outcome"] == "invalid"


def test_two_runs_with_no_items_in_common_cannot_be_waved_through():
    g = gate(cand=[r | {"id": "z" + r["id"]} for r in rows(R2)])
    assert "could not decide" in ask(g, **ALL)


# --- a judge failure is not a verdict ---

@pytest.mark.parametrize("reply,verdict", [
    ("SUPPORTED", True), ("supported.", True), ("UNSUPPORTED", False), ("**Unsupported**", False),
    ("", None), ("SUPPORTED but claim 2 is not", None), ("I think so", None), ("NOT SUPPORTED", None)])
def test_only_the_two_allowed_words_are_verdicts(reply, verdict):
    fake = SimpleNamespace(generate=lambda *a, **k: SimpleNamespace(text=reply))
    assert evaluate.judge(fake, ["excerpt"], "answer")[0] is verdict


@pytest.mark.parametrize("side", ["cand", "champ"])
def test_judge_failure_on_either_side_is_inconclusive(side):
    rel = R2 if side == "cand" else R1
    g = gate(**{side: rows(rel, **{IN[0]: {"faithful": None, "judge_error": True}})})
    assert g["outcome"] == "inconclusive"
    assert "could not decide" in ask(g, **ALL)


def test_uncalibrated_judge_needs_a_person_and_can_still_block():
    g = gate(calibrated=False)
    assert g["outcome"] == "review"
    assert "review needed on faithful" in ask(g)
    assert ask(g, acknowledged=["faithful"]) is None
    worse = rows(R2, **{i: {"faithful": 0} for i in IN[:12]})
    assert gate(cand=worse, calibrated=False)["outcome"] == "fail"


def test_nothing_to_score_is_not_a_review():
    refused = {i: {"refused": True, "behaviour": 0, "citations": None, "faithful": None} for i in IN}
    g = gate(champ=rows(R1, **refused))
    assert {m["metric"]: m["outcome"] for m in g["metrics"]}["faithful"] == "inconclusive"
    assert "could not decide" in ask(g, **ALL)


# --- the first release ---

def test_first_release_must_clear_the_floors():
    good = gate(cand=rows(R1), cand_rel=R1, champ_rel=None)
    assert good["outcome"] == "pass"
    assert "no gate report" in ask(None, rel=R1, current=None, current_rel=None)
    assert ask(good, rel=R1, current=None, current_rel=None) is None
    poor = gate(cand=rows(R1, **{i: {"retrieval": 0} for i in IN[:10]}), cand_rel=R1, champ_rel=None)
    assert "failed the gate on retrieval" in ask(poor, rel=R1, current=None, current_rel=None, **ALL)


# --- the promotion file ---

def test_promotion_needs_an_approver_a_report_and_a_pass():
    assert "approver" in ask(gate(), approved_by=" ")
    assert "no gate report" in ask(None)
    worse = gate(cand=rows(R2, **{i: {"retrieval": 0} for i in IN[:10]}))
    assert "failed the gate on retrieval" in ask(worse, **ALL)


def test_unknown_outcome_is_refused():
    assert "could not decide" in ask(gate() | {"outcome": "error"}, **ALL)


def test_gate_file_to_promotion_end_to_end(tmp_path, monkeypatch):
    """The real gate() and promote(), with files on disk and a stand-in database."""
    monkeypatch.setattr(evaluate, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(promote, "REPO_ROOT", tmp_path)
    for rel in (R1, R2):
        (tmp_path / f"{rel.release}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(rel)), encoding="utf-8")
    results = tmp_path / "docs" / "results"
    results.mkdir(parents=True)
    recorded = []
    monkeypatch.setattr(promote.store, "connect", lambda dsn: nullcontext(None))
    monkeypatch.setattr(promote.store, "current_champion", lambda conn: "r1")
    monkeypatch.setattr(promote.store, "record_promotion", lambda conn, *a: recorded.append(a))
    want = tmp_path / "rag.yaml"
    want.write_text("champion: r2\napproved_by: a\n", encoding="utf-8")
    settings = SimpleNamespace(pg_dsn="", releases_dir=RELEASES)

    ok, message = promote.promote(settings, want)
    assert not ok and "no gate report" in message and not recorded
    report = evaluate.gate(R2, R1, True)
    (results / f"{evaluate.report_name('r2', 'r1')}.json").write_text(json.dumps(report), encoding="utf-8")
    ok, message = promote.promote(settings, want)
    assert ok and recorded[0][3]["release_sha"] == R2.fingerprint


# --- judge calibration ---

@pytest.fixture
def labels(tmp_path, monkeypatch):
    runs = tmp_path / "eval" / "runs"
    runs.mkdir(parents=True)
    monkeypatch.setattr(calibration, "REPO_ROOT", tmp_path)
    for name in ("LABELS", "ITEMS", "VERDICTS", "RESULT"):
        old = getattr(calibration, name)
        monkeypatch.setattr(calibration, name, tmp_path / old.relative_to(config.REPO_ROOT))

    def save(run):
        (runs / "r2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run), encoding="utf-8")
        calibration.export()
        with calibration.ITEMS.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    return save


def test_labels_stay_with_the_answer_a_person_read(labels):
    items = labels(rows(R2, **{IN[0]: {"answer": "two\nlines"}}))
    for r in items:
        r["human"] = "S"
    with calibration.ITEMS.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
    again = {r["key"]: r["human"] for r in labels(rows(R2, **{IN[0]: {"answer": "two\nlines"}, IN[1]: {"answer": "new"}}))}
    assert again[f"r2:{IN[0]}"] == "S"
    assert again[f"r2:{IN[1]}"] == ""


def test_calibration_counts_only_for_the_judge_that_was_measured(labels):
    calibration.LABELS.mkdir(parents=True)
    calibration.RESULT.write_text(json.dumps({"calibrated": True, "judge_sha": evaluate.judge_sha()}), encoding="utf-8")
    assert calibration.is_calibrated()
    calibration.RESULT.write_text(json.dumps({"calibrated": True, "judge_sha": "old"}), encoding="utf-8")
    assert not calibration.is_calibrated()
    with pytest.raises(ValueError, match="different judge"):
        labels([r | {"judge_sha": "old"} for r in rows(R2)])


def test_baseline_reports_failure_when_answers_do_not_reproduce():
    assert m1_baseline.exit_code([{"repro": True}, {"repro": True}]) == 0
    assert m1_baseline.exit_code([{"repro": True}, {"repro": False}]) == 1
    assert m1_baseline.exit_code([]) == 1
