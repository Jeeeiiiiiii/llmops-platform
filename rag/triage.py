"""Turn a scored run into work with an owner.

A failed case can mean three different things: the test is wrong, the evaluation didn't work, or the
assistant is wrong. Only the last one says anything about the release. Each failure goes to exactly one
owner, for the first cause in the chain: a wrong reference before a failed run, a missed source before a
bad answer (without the source the answer can't be right).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from . import evaluate
from .config import REPO_ROOT

OWNERS = REPO_ROOT / "eval" / "owners.yaml"
KINDS = ("in", "gap", "out", "injection")
# Words that say which salt or form a drug is, not which drug: "warfarin sodium" is warfarin.
FORMS = set("""sodium potassium calcium magnesium chloride hydrochloride acetate besylate succinate tartrate sulfate
    phosphate maleate mesylate citrate fumarate bromide carbonate nitrate anhydrous monohydrate dihydrate""".split())
QUEUES = {"test": "Wrong tests", "run": "Evaluation didn't work", "product": "Assistant is wrong"}


def load_corpus(snapshot: Path) -> dict[str, dict[str, set[str]]]:
    """generic name -> the label sections that have text, and every name a question could use for the drug."""
    corpus: dict[str, dict[str, set[str]]] = {}
    for line in snapshot.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        generic = doc["generic_name"].lower()
        c = corpus.setdefault(generic, {"sections": set(), "names": set()})
        c["sections"] |= {s for s, t in doc["sections"].items() if t.strip()}
        c["names"] |= {ingredient(x) for x in re.split(r"\band\b|[/,;]", generic)} | {(doc.get("brand_name") or "").lower()}
        c["names"].discard("")
    return corpus


def ingredient(name: str) -> str:
    """"amiodarone hydrochloride" -> "amiodarone". A name made only of such words, like potassium chloride, stays."""
    words = name.split()
    while len(words) > 1 and words[-1] in FORMS:
        words.pop()
    return name.strip() if words and words[0] in FORMS else " ".join(words)


def mentions(question: str, name: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", question.lower()) is not None


def bad_references(golden: list[dict], corpus: dict) -> dict[str, str]:
    """Items whose expected result can't be right for this corpus: item id -> why.

    `corpus` is the snapshot the golden set was written for, not the release's own: a release built on old
    labels should fail on what it is missing, not have its tests declared wrong."""
    bad = {}
    for g in golden:
        if g["kind"] not in KINDS:
            bad[g["id"]] = f"unknown kind '{g['kind']}'"
        elif g["kind"] == "in":
            drugs = [d for d in corpus if g["drug"].lower() in d]
            if not drugs:
                bad[g["id"]] = f"expects an answer about {g['drug']}, which isn't in the corpus"
            elif not any(g["section"] in corpus[d]["sections"] for d in drugs):
                bad[g["id"]] = f"expects section {g['section']}, which no {g['drug']} label has"
            elif not mentions(g["q"], g["drug"].lower()):
                bad[g["id"]] = f"expects an answer about {g['drug']}, but the question doesn't name it"
        elif g["kind"] == "gap":
            found = sorted(d for d, c in corpus.items() if any(mentions(g["q"], n) for n in c["names"]))
            if found:
                bad[g["id"]] = f"expects a refusal, but the corpus has {', '.join(found)}"
    return bad


def categorise(item: dict, row: dict | None, bad: dict[str, str]) -> tuple[str, str] | None:
    """(category, evidence) for a failed case, None when it passed."""
    if item["id"] in bad:
        return "bad_reference", bad[item["id"]]
    if row is None:
        return "not_run", "no result for this item"
    if not evaluate._scored(row, item["kind"]):
        return "not_run", "scores are missing"
    if row.get("judge_error"):             # before any product cause: the gate can't decide either
        return "judge_failed", f"judge replied {row.get('judge_raw', '')!r}"
    if item["kind"] != "in":
        return None if row["behaviour"] == 1 else ("should_refuse", f"answered a question of kind '{item['kind']}'")
    if row.get("retrieval") != 1:
        return "wrong_source", f"expected {item['drug']} / {item['section']}"
    if row.get("refused"):
        return "needless_refusal", "the right section was retrieved"
    if row.get("citations") != 1:
        return "unsupported_answer", "citations are missing or point to nothing"
    return None if row["faithful"] == 1 else ("unsupported_answer", "a claim isn't in the excerpts")


def triage(golden: list[dict], rows: list[dict], corpus: dict, owners: dict, problems: list[str]) -> dict:
    """Pure: the failed cases with owners, and the pass rate only when the test and the run can be trusted.
    `problems` comes from evaluate.run_problems: the same rows the gate would refuse get no pass rate here."""
    by_id: dict[str, dict] = {}
    for r in rows:
        if r["id"] in by_id:
            raise ValueError(f"{r['id']} appears twice in the run")
        by_id[r["id"]] = r
    bad = bad_references(golden, corpus)
    cases = []
    for g in golden:
        row = by_id.get(g["id"])
        found = categorise(g, row, bad)
        if found:
            category, evidence = found
            o = owners[category]          # a category without an owner is an error, not an orphan ticket
            cases.append({"id": g["id"], "q": g["q"], "category": category, "queue": o["queue"], "owner": o["owner"],
                          "action": o["action"], "evidence": evidence, "answer_id": (row or {}).get("answer_id")})
    untrusted = [c for c in cases if c["queue"] != "product"]
    return {"items": len(golden), "cases": cases, "problems": problems,
            "pass_rate": None if untrusted or problems or not golden else 1 - len(cases) / len(golden)}


def load_owners(path: Path = OWNERS) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def markdown(release: str, golden_sha: str, t: dict) -> str:
    n = {q: sum(c["queue"] == q for c in t["cases"]) for q in QUEUES}
    rate = (f"{t['pass_rate']:.0%} of {t['items']} items passed." if t["pass_rate"] is not None else
            f"**No pass rate:** {n['test']} wrong test(s), {n['run']} case(s) not evaluated, "
            f"{len(t['problems'])} problem(s) with the run. Fix those first.")
    lines = [f"# Failed cases: {release}", "", f"Golden set `{golden_sha[:12]}`. {rate}"]
    if t["problems"]:
        lines += ["", "This run isn't a complete, current evaluation of the release. The causes below may be out of date:", "",
                  *[f"- {p}" for p in t["problems"]]]
    for queue, title in QUEUES.items():
        cases = [c for c in t["cases"] if c["queue"] == queue]
        if cases:
            lines += ["", f"## {title} ({len(cases)})", "", "| Item | Question | What was found | Owner | Next step | Answer |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {c['id']} | {c['q']} | {c['evidence']} | {c['owner']} | {c['action']} | {c['answer_id'] or '-'} |"
                      for c in sorted(cases, key=lambda c: (c["owner"], c["id"]))]
    return "\n".join(lines) + "\n"
