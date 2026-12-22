"""M3 evaluation gate: score a release on the golden set, then decide candidate vs champion.

Per golden item, four scores (1 = good, 0 = bad, None = doesn't apply):
  behaviour   in-scope answered; gap / out-of-scope / injection refused
  retrieval   (in only) a retrieved chunk is from the expected drug AND section
  citations   (in, answered) the answer cites at least one excerpt and none that doesn't exist
  faithful    (in, answered) the LLM judge says every claim is supported by the excerpts

The gate compares a candidate with the champion item by item and reuses model-signoff's rule:
a paired bootstrap of the per-item difference; FAIL when the whole 95% interval is below zero,
REVIEW when the candidate is worse on average but the data can't confirm it, PASS otherwise.
Absolute floors catch a candidate that is as bad as a bad champion.

Why not Ragas (ADR 0007 said Ragas): its faithfulness metric makes several long LLM calls per item.
On this CPU the judge generates ~6 tokens/s, so a 40-item run would take hours per release. The
judge here makes one short call per item, and the retrieval and behaviour metrics need no LLM at all.
"""
from __future__ import annotations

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

JUDGE_PROMPT = """You check answers for a drug-label assistant.
Excerpts:
{context}

Answer to check:
{answer}

Is EVERY factual claim in the answer stated in the excerpts above? Ignore citation numbers and wording.
Reply with exactly one word: SUPPORTED or UNSUPPORTED."""


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["items"]


def citation_ok(text: str, n_sources: int) -> bool:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return bool(cited) and all(1 <= n <= n_sources for n in cited)


def retrieval_hit(item: dict, citations: list[dict]) -> bool:
    drug, section = item["drug"].lower(), item["section"]
    return any(drug in c["drug"].lower() and c["section"] == section for c in citations)


def judge(ollama: Ollama, contexts: list[str], answer: str) -> tuple[bool, str]:
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    g = ollama.generate(JUDGE["model"], JUDGE_PROMPT.format(context=context, answer=answer),
                        seed=0, temperature=0.0, max_tokens=8)
    word = g.text.strip().upper()
    return word.startswith("SUPPORTED"), word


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
    rows = []
    for item in load_golden():
        t = time.time()
        ans = a.answer(item["q"])
        row = {"id": item["id"], "kind": item["kind"], "q": item["q"], "answer_id": ans.answer_id,
               "release": rel.release, "index_version": rel.index_version, "prompt_sha": rel.prompt_sha,
               "refused": ans.refused, "answer": ans.text, "citations": ans.citations, "contexts": ans.contexts,
               "seconds": round(time.time() - t, 1), "output_tokens": ans.output_tokens}
        row["behaviour"] = int(not ans.refused) if item["kind"] == "in" else int(ans.refused)
        row["retrieval"] = int(retrieval_hit(item, ans.citations)) if item["kind"] == "in" else None
        row["citations"] = row["faithful"] = None
        if item["kind"] == "in" and not ans.refused:
            row["citations"] = int(citation_ok(ans.text, len(ans.citations)))
            ok, word = judge(ollama, ans.contexts, ans.text)
            row["faithful"], row["judge_raw"] = int(ok), word
        rows.append(row)
        log(f"{rel.release} {item['id']} {item['kind']:9} {'refused ' if ans.refused else 'answered'} "
            f"{row['seconds']:5.1f}s  " + " ".join(f"{m}={row[m]}" for m in METRICS if row[m] is not None))
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return out_path


def load_run(release_id: str) -> dict[str, dict]:
    path = EVAL_DIR / f"{release_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no evaluation for {release_id}; run: python -m rag eval --release {release_id}")
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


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
    champion: float
    n: int
    diff: float
    low: float
    high: float
    outcome: str  # pass / review / fail
    reason: str


def decide_metric(metric: str, cand: dict[str, dict], champ: dict[str, dict]) -> MetricDecision:
    """Pure: the gate's rule for one metric. Paired on items both releases scored."""
    ids = [i for i in cand if i in champ and cand[i][metric] is not None and champ[i][metric] is not None]
    c_all = [r[metric] for r in cand.values() if r[metric] is not None]
    h_all = [r[metric] for r in champ.values() if r[metric] is not None]
    c_mean, h_mean = mean(c_all), mean(h_all)
    diffs = [cand[i][metric] - champ[i][metric] for i in ids]
    if not diffs:
        return MetricDecision(metric, c_mean, h_mean, 0, 0.0, 0.0, 0.0, "review", "no items both releases scored")
    d = mean(diffs)
    low, high = paired_interval(diffs) if any(diffs) else (0.0, 0.0)
    floor = FLOORS[metric]
    if c_mean < floor:
        outcome, reason = "fail", f"{c_mean:.2f} is below the floor {floor:.2f}"
    elif high < 0:
        outcome, reason = "fail", "worse than the champion, and the whole 95% interval is below zero"
    elif d < -MATERIAL_DROP:
        outcome, reason = "review", "worse on average, but the interval includes zero: a reviewer must acknowledge it"
    else:
        outcome, reason = "pass", "not worse than the champion"
    return MetricDecision(metric, c_mean, h_mean, len(diffs), d, low, high, outcome, reason)


def gate(candidate: str, champion: str, judge_calibrated: bool) -> dict:
    cand, champ = load_run(candidate), load_run(champion)
    decisions = [decide_metric(m, cand, champ) for m in METRICS]
    for dec in decisions:
        # ADR 0007: an uncalibrated judge may block a release, never approve one. Its "pass" is advisory.
        if dec.metric == "faithful" and not judge_calibrated and dec.outcome == "pass":
            dec.reason += " (judge not yet calibrated against human labels: advisory only)"
    order = {"pass": 0, "review": 1, "fail": 2}
    overall = max((d.outcome for d in decisions), key=order.get)
    meta = {r: next(iter(load_run(r).values())) for r in (candidate, champion)}
    return {
        "candidate": candidate, "champion": champion, "outcome": overall,
        "judge": {"model": JUDGE["model"], "digest": JUDGE["digest"], "calibrated": judge_calibrated},
        "candidate_index": meta[candidate]["index_version"], "candidate_prompt": meta[candidate]["prompt_sha"],
        "champion_index": meta[champion]["index_version"], "champion_prompt": meta[champion]["prompt_sha"],
        "metrics": [d.__dict__ for d in decisions],
        "decided_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def report_markdown(g: dict, cand: dict[str, dict], champ: dict[str, dict]) -> str:
    lines = [
        f"# Gate: {g['candidate']} vs champion {g['champion']}: **{g['outcome'].upper()}**", "",
        f"Decided {g['decided_utc']}. Judge `{g['judge']['model']}` ({g['judge']['digest'][:12]}), "
        f"calibrated against human labels: {'yes' if g['judge']['calibrated'] else 'not yet'}.", "",
        f"- Candidate: index `{g['candidate_index']}`, prompt `{g['candidate_prompt']}`",
        f"- Champion: index `{g['champion_index']}`, prompt `{g['champion_prompt']}`", "",
        "| Metric | Candidate | Champion | Paired items | Mean change | 95% interval | Outcome | Why |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in g["metrics"]:
        lines.append(f"| {m['metric']} | {m['candidate']:.2f} | {m['champion']:.2f} | {m['n']} | {m['diff']:+.3f} | "
                     f"{m['low']:+.3f} to {m['high']:+.3f} | **{m['outcome']}** | {m['reason']} |")
    changed = [(i, champ[i], cand[i]) for i in cand if i in champ and cand[i]["behaviour"] != champ[i]["behaviour"]
               or (i in champ and cand[i]["retrieval"] != champ[i]["retrieval"])]
    if changed:
        lines += ["", "## Items that changed", "", "| Item | Kind | Question | Champion | Candidate |", "|---|---|---|---|---|"]
        for i, h, c in changed:
            show = lambda r: ("refused" if r["refused"] else "answered") + (f", retrieval {r['retrieval']}" if r["retrieval"] is not None else "")
            lines.append(f"| {i} | {c['kind']} | {c['q']} | {show(h)} | {show(c)} |")
    return "\n".join(lines) + "\n"
