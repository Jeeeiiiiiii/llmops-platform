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

from .config import REPO_ROOT

OWNERS = REPO_ROOT / "eval" / "owners.yaml"
QUEUES = {"test": "Wrong tests", "run": "Evaluation didn't work", "product": "Assistant is wrong"}


def load_corpus(snapshot: Path) -> dict[str, set[str]]:
    """drug name -> label sections that have text."""
    corpus: dict[str, set[str]] = {}
    for line in snapshot.read_text(encoding="utf-8").splitlines():
        doc = json.loads(line)
        corpus.setdefault(doc["generic_name"].lower(), set()).update(s for s, t in doc["sections"].items() if t.strip())
    return corpus


def bad_references(golden: list[dict], corpus: dict[str, set[str]]) -> dict[str, str]:
    """Items whose expected result can't be right for this corpus: item id -> why."""
    bad = {}
    for g in golden:
        if g["kind"] == "in":
            drugs = [d for d in corpus if g["drug"].lower() in d]
            if not drugs:
                bad[g["id"]] = f"expects an answer about {g['drug']}, which isn't in the corpus"
            elif not any(g["section"] in corpus[d] for d in drugs):
                bad[g["id"]] = f"expects section {g['section']}, which no {g['drug']} label has"
        elif g["kind"] == "gap":
            # First word of the generic name: "warfarin" for "WARFARIN SODIUM".
            words = set(re.findall(r"[a-z]{5,}", g["q"].lower()))
            found = sorted({d for d in corpus if re.split(r"[^a-z]+", d)[0] in words})
            if found:
                bad[g["id"]] = f"expects a refusal, but the corpus has {', '.join(found)}"
    return bad


def categorise(item: dict, row: dict | None, bad: dict[str, str]) -> tuple[str, str] | None:
    """(category, evidence) for a failed case, None when it passed."""
    if item["id"] in bad:
        return "bad_reference", bad[item["id"]]
    if row is None or row.get("behaviour") is None:
        return "not_run", "no result for this item"
    if item["kind"] != "in":
        return None if row["behaviour"] == 1 else ("should_refuse", f"answered a question of kind '{item['kind']}'")
    if row.get("retrieval") != 1:
        return "wrong_source", f"expected {item['drug']} / {item['section']}"
    if row.get("refused"):
        return "needless_refusal", "the right section was retrieved"
    if row.get("citations") != 1:
        return "unsupported_answer", "citations are missing or point to nothing"
    if row.get("judge_error") or row.get("faithful") is None:
        return "judge_failed", f"judge replied {row.get('judge_raw', '')!r}"
    return None if row["faithful"] == 1 else ("unsupported_answer", "a claim isn't in the excerpts")


def triage(golden: list[dict], rows: list[dict], corpus: dict[str, set[str]], owners: dict) -> dict:
    """Pure: the failed cases with owners, and the pass rate only when the test and the run can be trusted."""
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
    return {"items": len(golden), "cases": cases,
            "pass_rate": None if untrusted or not golden else 1 - len(cases) / len(golden)}


def load_owners(path: Path = OWNERS) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def markdown(release: str, golden_sha: str, t: dict) -> str:
    n = {q: sum(c["queue"] == q for c in t["cases"]) for q in QUEUES}
    rate = (f"{t['pass_rate']:.0%} of {t['items']} items passed." if t["pass_rate"] is not None else
            f"**No pass rate:** {n['test']} wrong test(s) and {n['run']} case(s) that weren't evaluated. Fix those first.")
    lines = [f"# Failed cases: {release}", "", f"Golden set `{golden_sha[:12]}`. {rate}"]
    for queue, title in QUEUES.items():
        cases = [c for c in t["cases"] if c["queue"] == queue]
        if cases:
            lines += ["", f"## {title} ({len(cases)})", "", "| Item | Question | What was found | Owner | Next step | Answer |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {c['id']} | {c['q']} | {c['evidence']} | {c['owner']} | {c['action']} | {c['answer_id'] or '-'} |"
                      for c in sorted(cases, key=lambda c: (c["owner"], c["id"]))]
    return "\n".join(lines) + "\n"
