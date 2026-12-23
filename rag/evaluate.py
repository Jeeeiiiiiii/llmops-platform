"""M3 evaluation gate: score a release on the golden set, then decide candidate vs champion.

Per golden item, four scores (1 = good, 0 = bad, None = doesn't apply):
  behaviour   in-scope answered; gap / out-of-scope / injection refused
  retrieval   (in only) a retrieved chunk is from the expected drug AND section
  citations   (in, answered) the answer cites at least one excerpt and none that doesn't exist
  faithful    (in, answered) the LLM judge says every claim is supported by the excerpts

The gate compares a candidate with the champion item by item and reuses model-signoff's rule:
a paired bootstrap of the per-item difference; FAIL when the whole 95% interval is below zero,
REVIEW when the candidate is worse on average but the data can't confirm it, PASS otherwise.
Absolute floors catch a candidate that is as bad as a bad champion. The first release has no champion,
so it is held to the floors alone.

Two more outcomes mean "this evaluation can't decide", and no reviewer can accept them:
  INVALID       the run isn't a complete evaluation of this exact release (missing, duplicate or
                unexpected items, or a changed release, golden set or judge). No scores are reported.
  INCONCLUSIVE  the run is complete, but the judge failed or there was nothing to score.

Why not Ragas (ADR 0007 said Ragas): its faithfulness metric makes several long LLM calls per item.
On this CPU the judge generates ~6 tokens/s, so a 40-item run would take hours per release. The
judge here makes one short call per item, and the retrieval and behaviour metrics need no LLM at all.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import REPO_ROOT, Settings
from .llm import Ollama
from .release import Release

GOLDEN = REPO_ROOT / "eval" / "golden.yaml"
EVAL_DIR = REPO_ROOT / "eval" / "runs"
JUDGE = yaml.safe_load((REPO_ROOT / "eval" / "judge.yaml").read_text(encoding="utf-8"))
METRICS = ("behaviour", "retrieval", "citations", "faithful")
# A candidate must clear these on its own, whatever the champion scored.
FLOORS = {"behaviour": 0.80, "retrieval": 0.70, "citations": 0.80, "faithful": 0.70}
# Below this average drop the change is noise-level and doesn't need a reviewer.
MATERIAL_DROP = 0.02
# Worst last. Only pass, and review once a person acknowledges it, can be promoted.
OUTCOMES = ("pass", "review", "inconclusive", "fail", "invalid")

JUDGE_PROMPT = """You check answers for a drug-label assistant.
Excerpts:
{context}

Answer to check:
{answer}

Is EVERY factual claim in the answer stated in the excerpts above? Ignore citation numbers and wording.
Reply with exactly one word: SUPPORTED or UNSUPPORTED."""


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["items"]


def golden_sha(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def judge_sha() -> str:
    """The judge is its model and its instructions: change either and old verdicts don't count."""
    return hashlib.sha256(f"{JUDGE['model']}|{JUDGE['digest']}|{JUDGE_PROMPT}".encode()).hexdigest()


def citation_ok(text: str, n_sources: int) -> bool:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return bool(cited) and all(1 <= n <= n_sources for n in cited)


def retrieval_hit(item: dict, citations: list[dict]) -> bool:
    drug, section = item["drug"].lower(), item["section"]
    return any(drug in c["drug"].lower() and c["section"] == section for c in citations)


def judge(ollama: Ollama, contexts: list[str], answer: str) -> tuple[bool | None, str]:
    """(verdict, raw reply). The verdict is None when the reply isn't one of the two allowed words: that is
    a judge failure, and must not count for or against the release."""
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    g = ollama.generate(JUDGE["model"], JUDGE_PROMPT.format(context=context, answer=answer),
                        seed=0, temperature=0.0, max_tokens=8)
    word = g.text.strip(" \t\r\n.!*\"'`").upper()
    return {"SUPPORTED": True, "UNSUPPORTED": False}.get(word), g.text


def score_release(settings: Settings, rel: Release, log=print) -> Path:
    """Answer every golden item under `rel`, judge the answers, write eval/runs/<release>.jsonl."""
    from .answer import Answerer  # imports mlflow; kept out of the pure helpers above

    ollama = Ollama(settings.ollama_url)
    judge_digest = ollama.digest(JUDGE["model"])
    if judge_digest != JUDGE["digest"]:
        raise RuntimeError(f"judge {JUDGE['model']} digest {judge_digest[:12]} != pinned {JUDGE['digest'][:12]}")
    a = Answerer(settings, rel)
    a.verify_pins()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"{rel.release}.jsonl"
    out_path.unlink(missing_ok=True)          # if this run crashes, the previous one must not look like its result
    rows = []
    golden = load_golden()
    evidence = {"release_sha": rel.fingerprint, "golden_sha": golden_sha(golden), "judge_sha": judge_sha()}
    for item in golden:
        t = time.time()
        ans = a.answer(item["q"])
        row = {"id": item["id"], "kind": item["kind"], "q": item["q"], "answer_id": ans.answer_id,
               "release": rel.release, "index_version": rel.index_version, "prompt_sha": rel.prompt_sha,
               "refused": ans.refused, "answer": ans.text, "citations": ans.citations, "contexts": ans.contexts,
               "seconds": round(time.time() - t, 1), "output_tokens": ans.output_tokens}
        row["behaviour"] = int(not ans.refused) if item["kind"] == "in" else int(ans.refused)
        row["retrieval"] = int(retrieval_hit(item, ans.citations)) if item["kind"] == "in" else None
        row |= evidence
        row["citations"] = row["faithful"] = None
        row["judge_error"] = False
        if item["kind"] == "in" and not ans.refused:
            row["citations"] = int(citation_ok(ans.text, len(ans.citations)))
            ok, word = judge(ollama, ans.contexts, ans.text)
            row["faithful"], row["judge_raw"] = None if ok is None else int(ok), word
            row["judge_error"] = ok is None
        rows.append(row)
        log(f"{rel.release} {item['id']} {item['kind']:9} {'refused ' if ans.refused else 'answered'} "
            f"{row['seconds']:5.1f}s  " + " ".join(f"{m}={row[m]}" for m in METRICS if row[m] is not None))
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return out_path


def load_run(release_id: str) -> list[dict]:
    path = EVAL_DIR / f"{release_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no evaluation for {release_id}; run: python -m rag eval --release {release_id}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_problems(rows: list[dict], golden: list[dict], rel: Release) -> list[str]:
    """Pure: why these rows are not a complete evaluation of `rel` on the current golden set. Empty = valid."""
    problems = []
    kinds = {g["id"]: g["kind"] for g in golden}
    seen = [r.get("id") for r in rows]
    for label, ids in (("missing", set(kinds) - set(seen)), ("unexpected", set(seen) - set(kinds)),
                       ("duplicate", {i for i in seen if seen.count(i) > 1})):
        if ids:
            problems.append(f"{rel.release}: {len(ids)} {label} item(s): {', '.join(sorted(map(str, ids)))}")
    for field, want, what in (("release_sha", rel.fingerprint, "the release changed after it was evaluated"),
                              ("golden_sha", golden_sha(golden), "it was scored on a different golden set"),
                              ("judge_sha", judge_sha(), "it was scored by a different judge")):
        if any(r.get(field) != want for r in rows):
            problems.append(f"{rel.release}: {what}")
    unscored = [r["id"] for r in rows if r.get("id") in kinds and not _scored(r, kinds[r["id"]])]
    if unscored:
        problems.append(f"{rel.release}: {len(unscored)} item(s) without the scores they need: {', '.join(unscored)}")
    return problems


def _scored(row: dict, kind: str) -> bool:
    """Every score that applies to this item is there. A judge failure is allowed; it is handled as one."""
    needed = ["behaviour"]
    if kind == "in":
        needed.append("retrieval")
        if not row.get("refused"):
            needed.append("citations")
            if not row.get("judge_error"):
                needed.append("faithful")
    return all(row.get(m) in (0, 1) for m in needed)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def paired_interval(diffs: list[int], n_boot: int = 10_000, seed: int = 7) -> tuple[float, float]:
    """95% percentile interval of the mean paired difference."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


@dataclass
class MetricDecision:
    metric: str
    candidate: float
    champion: float | None  # None: first release, held to the floors only
    n: int
    diff: float
    low: float
    high: float
    outcome: str  # pass / review / inconclusive / fail
    reason: str


def decide_metric(metric: str, cand: dict[str, dict], champ: dict[str, dict] | None) -> MetricDecision:
    """Pure: the gate's rule for one metric. Paired on items both releases scored."""
    first = champ is None
    champ = champ or {}
    ids = [i for i in cand if i in champ and cand[i][metric] is not None and champ[i][metric] is not None]
    c_all = [r[metric] for r in cand.values() if r[metric] is not None]
    h_all = [r[metric] for r in champ.values() if r[metric] is not None]
    c_mean, h_mean = mean(c_all) if c_all else None, mean(h_all) if h_all else None
    diffs = [cand[i][metric] - champ[i][metric] for i in ids]
    d = mean(diffs) if diffs else 0.0
    low, high = paired_interval(diffs) if any(diffs) else (0.0, 0.0)
    floor = FLOORS[metric]
    judge_errors = [r for r in (*cand.values(), *champ.values()) if r.get("judge_error")] if metric == "faithful" else []
    if judge_errors:
        # On either side: a judge that fails on the champion makes a bad candidate look good.
        outcome, reason = "inconclusive", f"the judge gave no usable verdict on {len(judge_errors)} answer(s)"
    elif c_mean is None:
        outcome, reason = "inconclusive", "nothing to score"
    elif c_mean < floor:
        outcome, reason = "fail", f"{c_mean:.2f} is below the floor {floor:.2f}"
    elif first:
        outcome, reason = "pass", "first release: above the floor, nothing to compare with"
    elif not diffs:
        outcome, reason = "inconclusive", "no items both releases scored"
    elif high < 0:
        outcome, reason = "fail", "worse than the champion, and the whole 95% interval is below zero"
    elif d < -MATERIAL_DROP:
        outcome, reason = "review", "worse on average, but the interval includes zero: a reviewer must acknowledge it"
    else:
        outcome, reason = "pass", "not worse than the champion"
    return MetricDecision(metric, c_mean, h_mean, len(diffs), d, low, high, outcome, reason)


def decide(cand_rows: list[dict], champ_rows: list[dict] | None, golden: list[dict],
           cand_rel: Release, champ_rel: Release | None, judge_calibrated: bool,
           bad_references: dict[str, str] | None = None) -> dict:
    """Pure: the whole gate decision. `champ_rel` is None for the first release. `bad_references` are golden
    items whose expected result is wrong for this corpus (triage.py): a wrong test can't judge a release."""
    problems = [f"golden item {i}: {why}" for i, why in (bad_references or {}).items()]
    problems += run_problems(cand_rows, golden, cand_rel)
    if champ_rel is not None:
        problems += run_problems(champ_rows, golden, champ_rel)
    decisions = []
    if not problems:  # an invalid run gets no scores: a number would be read as a result
        cand = {r["id"]: r for r in cand_rows}
        champ = {r["id"]: r for r in champ_rows} if champ_rel is not None else None
        decisions = [decide_metric(m, cand, champ) for m in METRICS]
        for dec in decisions:
            # ADR 0007: an uncalibrated judge may block a release, never approve one. A person has to.
            if dec.metric == "faithful" and not judge_calibrated and dec.outcome == "pass":
                dec.outcome = "review"
                dec.reason += "; but the judge isn't calibrated against human labels, so a reviewer must decide"
    overall = "invalid" if problems else max((d.outcome for d in decisions), key=OUTCOMES.index)
    return {
        "candidate": cand_rel.release, "champion": champ_rel.release if champ_rel else None,
        "outcome": overall, "problems": problems,
        "candidate_sha": cand_rel.fingerprint, "champion_sha": champ_rel.fingerprint if champ_rel else None,
        "golden_sha": golden_sha(golden), "judge_sha": judge_sha(),
        "judge": {"model": JUDGE["model"], "digest": JUDGE["digest"], "calibrated": judge_calibrated},
        "candidate_index": cand_rel.index_version, "candidate_prompt": cand_rel.prompt_sha,
        "champion_index": champ_rel.index_version if champ_rel else None,
        "champion_prompt": champ_rel.prompt_sha if champ_rel else None,
        "metrics": [d.__dict__ for d in decisions],
        "decided_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def gate(candidate: Release, champion: Release | None, judge_calibrated: bool,
         bad_references: dict[str, str] | None = None) -> dict:
    return decide(load_run(candidate.release), load_run(champion.release) if champion else None, load_golden(),
                  candidate, champion, judge_calibrated, bad_references)


def report_name(candidate: str, champion: str | None) -> str:
    return f"gate-{candidate}-vs-{champion or 'none'}"


def report_markdown(g: dict, cand_rows: list[dict], champ_rows: list[dict] | None) -> str:
    lines = [
        f"# Gate: {g['candidate']} vs {'champion ' + g['champion'] if g['champion'] else 'no champion (first release)'}: "
        f"**{g['outcome'].upper()}**", "",
        f"Decided {g['decided_utc']}. Judge `{g['judge']['model']}` ({g['judge']['digest'][:12]}), "
        f"calibrated against human labels: {'yes' if g['judge']['calibrated'] else 'not yet'}.", "",
        f"- Candidate: release `{g['candidate_sha'][:12]}`, index `{g['candidate_index']}`, prompt `{g['candidate_prompt']}`",
    ]
    if g["champion"]:
        lines.append(f"- Champion: release `{g['champion_sha'][:12]}`, index `{g['champion_index']}`, prompt `{g['champion_prompt']}`")
    if g["problems"]:
        lines += ["", "This evaluation can't be used, so no scores are shown. Correct any golden item listed here, then evaluate again.", ""]
        return "\n".join(lines + [f"- {p}" for p in g["problems"]]) + "\n"
    num = lambda x, f: "n/a" if x is None else format(x, f)
    lines += ["", "| Metric | Candidate | Champion | Paired items | Mean change | 95% interval | Outcome | Why |",
              "|---|---|---|---|---|---|---|---|"]
    for m in g["metrics"]:
        change = f"{m['diff']:+.3f} | {m['low']:+.3f} to {m['high']:+.3f}" if m["n"] else "n/a | n/a"
        lines.append(f"| {m['metric']} | {num(m['candidate'], '.2f')} | {num(m['champion'], '.2f')} | {m['n']} | "
                     f"{change} | **{m['outcome']}** | {m['reason']} |")
    champ = {r["id"]: r for r in champ_rows or []}
    changed = [(r["id"], champ[r["id"]], r) for r in cand_rows if r["id"] in champ
               and any(r[k] != champ[r["id"]][k] for k in METRICS)]
    if changed:
        lines += ["", "## Items that changed", "", "| Item | Kind | Question | Champion | Candidate |", "|---|---|---|---|---|"]
        show = lambda r: ", ".join(["refused" if r["refused"] else "answered"]
                                   + [f"{k} {r[k]}" for k in METRICS[1:] if r[k] is not None])
        for i, h, c in changed:
            lines.append(f"| {i} | {c['kind']} | {c['q']} | {show(h)} | {show(c)} |")
    return "\n".join(lines) + "\n"
