"""Measure how far the LLM judge can be trusted: its verdicts against a person's labels (ADR 0007).

  label-export  writes eval/labels/judge-items.csv: every judged answer from eval/runs/, with the
                excerpts it was judged against and an empty `human` column. The judge's verdicts go to a
                separate file so they can't sway the person labelling.
  label-score   reads the filled-in csv (S = supported, U = unsupported), computes Cohen's kappa,
                accuracy and the judge's precision and recall for UNSUPPORTED, and writes
                eval/labels/calibration.json. The gate treats the judge as calibrated only when at least
                MIN_LABELS items are labelled and kappa reaches THRESHOLD, and only for the judge
                (model and prompt) that was measured.

A label belongs to one answer and its excerpts. When a release is evaluated again and the answer changes,
the old label is dropped, not carried over to text nobody read.
"""
import csv
import json

from . import evaluate
from .config import REPO_ROOT

LABELS = REPO_ROOT / "eval" / "labels"
ITEMS = LABELS / "judge-items.csv"
VERDICTS = LABELS / "judge-verdicts.json"
RESULT = LABELS / "calibration.json"
THRESHOLD = 0.6  # "substantial" agreement (Landis and Koch)
MIN_LABELS = 50


def export() -> str:
    LABELS.mkdir(parents=True, exist_ok=True)
    rows, verdicts = [], {}
    for run in sorted((REPO_ROOT / "eval" / "runs").glob("*.jsonl")):
        for r in map(json.loads, run.read_text(encoding="utf-8").splitlines()):
            if r.get("faithful") is None:
                continue
            if r.get("judge_sha") != evaluate.judge_sha():
                raise ValueError(f"{run.name} was scored by a different judge; evaluate it again first")
            key = f"{r['release']}:{r['id']}"
            verdicts[key] = "S" if r["faithful"] else "U"
            excerpts = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(r["contexts"]))
            rows.append({"key": key, "question": r["q"], "answer": r["answer"], "excerpts": excerpts, "human": ""})
    if ITEMS.exists():  # keep labels already entered
        with ITEMS.open(encoding="utf-8-sig", newline="") as f:
            done = {(r["key"], r["answer"], r["excerpts"]): r["human"] for r in csv.DictReader(f)}
        for r in rows:
            r["human"] = done.get((r["key"], r["answer"], r["excerpts"]), "")
    with ITEMS.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "question", "answer", "excerpts", "human"])
        w.writeheader()
        w.writerows(rows)
    VERDICTS.write_text(json.dumps({"judge_sha": evaluate.judge_sha(), "verdicts": verdicts}, indent=2) + "\n", encoding="utf-8")
    return f"wrote {len(rows)} items to {ITEMS}"


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def score() -> dict:
    exported = json.loads(VERDICTS.read_text(encoding="utf-8"))
    verdicts = exported["verdicts"]
    pairs = [(r["human"].strip().upper()[:1], verdicts[r["key"]])
             for r in csv.DictReader(ITEMS.open(encoding="utf-8-sig")) if r["human"].strip()]
    pairs = [(h, j) for h, j in pairs if h in ("S", "U")]
    if not pairs:
        return {"labelled": 0, "calibrated": False, "note": "no labels yet: fill the human column with S or U"}
    human, judge = [h for h, _ in pairs], [j for _, j in pairs]
    tp = sum(h == "U" and j == "U" for h, j in pairs)
    result = {
        "labelled": len(pairs), "kappa": round(cohen_kappa(human, judge), 3),
        "accuracy": round(sum(h == j for h, j in pairs) / len(pairs), 3),
        "judge_unsupported_precision": round(tp / max(1, judge.count("U")), 3),
        "judge_unsupported_recall": round(tp / max(1, human.count("U")), 3),
        "human_unsupported": human.count("U"), "threshold": THRESHOLD, "min_labels": MIN_LABELS,
        "judge_sha": exported["judge_sha"],
    }
    result["calibrated"] = result["labelled"] >= MIN_LABELS and result["kappa"] >= THRESHOLD
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def is_calibrated() -> bool:
    if not RESULT.exists():
        return False
    r = json.loads(RESULT.read_text(encoding="utf-8"))
    return bool(r.get("calibrated")) and r.get("judge_sha") == evaluate.judge_sha()
