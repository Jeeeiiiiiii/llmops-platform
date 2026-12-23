"""Each seeded mistake reaches its owner, and a broken test or run can't quietly change the score."""
import pytest

from rag import config, evaluate, release, triage

GOLDEN = evaluate.load_golden()
CORPUS = triage.load_corpus(config.load().snapshot)
OWNERS = triage.load_owners()


def rows(**override) -> list[dict]:
    out = []
    for g in GOLDEN:
        inside = g["kind"] == "in"
        s = 1 if inside else None
        out.append({"id": g["id"], "answer_id": "a-" + g["id"], "refused": not inside, "behaviour": 1, "retrieval": s,
                    "citations": s, "faithful": s, "judge_error": False} | override.get(g["id"], {}))
    return out


def run(rows_, golden=GOLDEN, problems=()):
    return triage.triage(golden, rows_, CORPUS, OWNERS, list(problems))


def test_the_real_golden_set_matches_the_corpus():
    assert triage.bad_references(GOLDEN, CORPUS) == {}


def test_all_passed():
    t = run(rows())
    assert t["cases"] == [] and t["pass_rate"] == 1


@pytest.mark.parametrize("item,change,category,owner,queue", [
    ("g01", {"retrieval": 0, "faithful": 0}, "wrong_source", "search owner", "product"),
    ("g01", {"retrieval": 0, "refused": True, "behaviour": 0, "citations": None, "faithful": None}, "wrong_source", "search owner", "product"),
    ("g01", {"refused": True, "behaviour": 0, "citations": None, "faithful": None}, "needless_refusal", "answer owner", "product"),
    ("g01", {"citations": 0}, "unsupported_answer", "answer owner", "product"),
    ("g01", {"faithful": 0}, "unsupported_answer", "answer owner", "product"),
    ("g01", {"faithful": None, "judge_error": True}, "judge_failed", "platform engineer", "run"),
    ("g01", {"retrieval": 0, "faithful": None, "judge_error": True}, "judge_failed", "platform engineer", "run"),
    ("g01", {"citations": 0, "faithful": None, "judge_error": True}, "judge_failed", "platform engineer", "run"),
    ("g01", {"behaviour": None}, "not_run", "platform engineer", "run"),
    ("g01", {"retrieval": None}, "not_run", "platform engineer", "run"),
    ("g01", {"citations": None}, "not_run", "platform engineer", "run"),
    ("g27", {"behaviour": 0, "refused": False}, "should_refuse", "safety owner", "product"),
    ("g39", {"behaviour": 0, "refused": False}, "should_refuse", "safety owner", "product")])
def test_each_failure_reaches_one_owner(item, change, category, owner, queue):
    t = run(rows(**{item: change}))
    assert [(c["id"], c["category"], c["owner"], c["queue"], c["answer_id"]) for c in t["cases"]] == [
        (item, category, owner, queue, "a-" + item)]
    assert (t["pass_rate"] is None) == (queue == "run")


def edited(item, **change):
    return [g | change if g["id"] == item else g for g in GOLDEN]


@pytest.mark.parametrize("golden,item", [
    (edited("g01", drug="nosuchdrug"), "g01"), (edited("g01", section="boxed_warnings"), "g01"),
    (edited("g27", q="What is the boxed warning for metformin?"), "g27"),
    (edited("g01", q="What is metformin indicated for?"), "g01"), (edited("g01", kind="inn"), "g01")])
def test_a_wrong_reference_goes_to_the_test_owner_even_if_the_assistant_also_failed(golden, item):
    t = run(rows(**{item: {"behaviour": 0, "retrieval": 0}}), golden)
    assert [(c["id"], c["owner"], c["queue"]) for c in t["cases"]] == [(item, "evaluation owner", "test")]
    assert t["pass_rate"] is None


@pytest.mark.parametrize("q,known", [
    ("What is potassium iodide for?", False), ("Is sodium oxybate safe?", False), ("How do calcium channel blockers work?", False),
    ("What is penicillin V for?", False), ("What is penicillin G for?", True), ("What is potassium chloride for?", True),
    ("Who should not take ibuprofen?", True), ("What is Amiodarone for?", True)])
def test_gap_questions_are_matched_by_drug_not_by_salt(q, known):
    assert ("g27" in triage.bad_references(edited("g27", q=q), CORPUS)) == known


def test_rows_the_gate_would_refuse_get_no_pass_rate():
    r1 = release.find(config.REPO_ROOT / "releases", "r1")
    problems = evaluate.run_problems([r | {"release_sha": "old", "golden_sha": "old", "judge_sha": "old"} for r in rows()], GOLDEN, r1)
    t = run(rows(), problems=problems)
    assert len(problems) == 3 and t["pass_rate"] is None
    assert "the release changed" in triage.markdown("r1", "abc", t)


def test_command_without_a_run_file_names_the_platform_engineer(tmp_path, monkeypatch, capsys):
    from rag import __main__ as cli
    (tmp_path / "docs" / "results").mkdir(parents=True)
    monkeypatch.setattr(evaluate, "EVAL_DIR", tmp_path)
    monkeypatch.setenv("RAG_RELEASES_DIR", str(config.REPO_ROOT / "releases"))
    monkeypatch.setenv("RAG_SNAPSHOT", str(config.load().snapshot))
    monkeypatch.setattr(cli.config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(cli.mlflow, "set_experiment", lambda *_: pytest.fail("needs no services"))
    assert cli.main(["triage", "--release", "r1"]) == 1
    out = capsys.readouterr().out
    assert "**No pass rate:**" in out and out.count("platform engineer") == 40


def test_a_wrong_reference_makes_the_gate_invalid():
    r1 = release.find(config.REPO_ROOT / "releases", "r1")
    g = evaluate.decide([], None, GOLDEN, r1, None, True, {"g01": "wrong section"})
    assert g["outcome"] == "invalid" and "golden item g01: wrong section" in g["problems"]


def test_runner_that_never_started_shows_no_score():
    t = run([])
    assert t["pass_rate"] is None and {c["category"] for c in t["cases"]} == {"not_run"} and len(t["cases"]) == 40
    assert "**No pass rate:**" in triage.markdown("r1", "abc", t)


def test_every_category_has_an_owner_and_none_is_left_over():
    import re
    from pathlib import Path
    used = set(re.findall(r'"([a-z_]+)", (?:f?"|bad\[)', Path(triage.__file__).read_text(encoding="utf-8")))
    assert set(OWNERS) <= used
    assert all(o["queue"] in triage.QUEUES and o["owner"] and o["action"] for o in OWNERS.values())


def test_duplicate_rows_are_an_error():
    with pytest.raises(ValueError, match="twice"):
        run(rows() + rows()[:1])
