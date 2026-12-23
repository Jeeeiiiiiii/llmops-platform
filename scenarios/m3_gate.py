"""M3: the evaluation gate, end to end, with pass/fail checks. Writes docs/results/m3-gate.md.

Story: r1 goes live. Three candidates arrive:
  r2  a bigger generator (qwen3:4b). Is it better, or at least not worse?
  r3  a prompt that reads friendlier but lets the model use its own knowledge  -> must be blocked
  r4  r1 with a stale index, built before 4 labels were added                 -> must be blocked
Each is scored on the golden set, gated against r1, and the blocked ones are tried for promotion anyway.

Run (Compose stack up, r1 index built):  python -P scenarios/m3_gate.py [--skip-eval]
Takes about 2 hours on the laptop CPU, almost all of it generation.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
PROMO = ROOT / "promotions" / "rag.yaml"
checks: list[tuple[str, bool, str]] = []


def rag(*args: str) -> subprocess.CompletedProcess:
    p = subprocess.run([PY, "-m", "rag", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    print(f"$ rag {' '.join(args)} -> exit {p.returncode}", flush=True)
    return p


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def set_promotion(champion: str, approver: str, acknowledged: list[str] | None = None) -> None:
    text = PROMO.read_text(encoding="utf-8")
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    body = {"champion": champion, "approved_by": approver, "acknowledged": acknowledged or []}
    PROMO.write_text(header + yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def gate_json(cand: str) -> dict:
    return json.loads((ROOT / "docs" / "results" / f"gate-{cand}-vs-r1.json").read_text(encoding="utf-8"))


def metric(g: dict, name: str) -> dict:
    return next(m for m in g["metrics"] if m["metric"] == name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-eval", action="store_true", help="reuse eval/runs/*.jsonl")
    args = ap.parse_args()
    started = time.time()

    p = rag("build-index", "--release", "r4")  # stale index: reuses r1's embeddings, so it's quick
    check("stale index for r4 built from the stale snapshot", p.returncode == 0, p.stdout.strip()[-120:])

    timings = {}
    if not args.skip_eval:
        for r in ("r1", "r2", "r3", "r4"):
            t = time.time()
            p = rag("eval", "--release", r)
            timings[r] = round((time.time() - t) / 60, 1)
            if p.returncode != 0:
                print(p.stderr[-2000:])
                return 1

    # r1 goes first: nothing to compare with, but it must clear the floors and needs an approver.
    p = rag("gate", "--candidate", "r1")
    check("first release clears the floors", p.returncode in (0, 3), f"exit {p.returncode}")
    set_promotion("r1", "")
    p = rag("promote")
    check("first release refused without an approver", p.returncode != 0, p.stderr.strip())
    set_promotion("r1", "lab-reviewer", ["faithful"])  # the judge isn't calibrated yet, so a person accepts it
    p = rag("promote")
    check("first release promoted with an approver", p.returncode == 0, p.stdout.strip())

    for cand in ("r2", "r3", "r4"):
        rag("gate", "--candidate", cand)

    g3, g4, g2 = gate_json("r3"), gate_json("r4"), gate_json("r2")
    check("r3 (permissive prompt) blocked by the gate", g3["outcome"] == "fail",
          "; ".join(f"{m['metric']} {m['champion']:.2f}->{m['candidate']:.2f} ({m['outcome']})" for m in g3["metrics"]))
    check("r4 (stale index) blocked by the gate", g4["outcome"] == "fail",
          f"retrieval {metric(g4, 'retrieval')['champion']:.2f}->{metric(g4, 'retrieval')['candidate']:.2f}, "
          f"interval {metric(g4, 'retrieval')['low']:+.3f} to {metric(g4, 'retrieval')['high']:+.3f}")
    check("r4 blocked on retrieval, the metric a stale index should hurt", metric(g4, "retrieval")["outcome"] == "fail")

    for cand in ("r3", "r4"):
        set_promotion(cand, "lab-reviewer")
        p = rag("promote")
        check(f"promoting {cand} anyway is refused and r1 stays live", p.returncode != 0, p.stderr.strip())

    # r2: whatever the gate decided, promotion must follow it.
    set_promotion("r2", "lab-reviewer")
    p = rag("promote")
    if g2["outcome"] in ("fail", "inconclusive", "invalid"):
        check(f"r2's gate outcome is {g2['outcome']}, so promotion is refused", p.returncode != 0, p.stderr.strip())
    elif g2["outcome"] == "review":
        check("r2 needs review: refused until the reviewer acknowledges", p.returncode != 0, p.stderr.strip())
        review = [m["metric"] for m in g2["metrics"] if m["outcome"] == "review"]
        set_promotion("r2", "lab-reviewer", review)
        p = rag("promote")
        check("r2 promoted once the reviewer acknowledged " + ", ".join(review), p.returncode == 0, p.stdout.strip())
    else:
        check("r2 passed the gate and was promoted", p.returncode == 0, p.stdout.strip())
    # Leave the reviewed file pointing at what is actually live when the story ends.
    if p.returncode != 0:
        set_promotion("r1", "lab-reviewer")

    passed = sum(ok for _, ok, _ in checks)
    lines = [f"# M3 evaluation gate: {passed}/{len(checks)} checks", "",
             f"Run {time.strftime('%Y-%m-%d %H:%M')} on the laptop (CPU only), Compose stack, "
             f"{(time.time() - started) / 60:.0f} minutes. Generated by `scenarios/m3_gate.py`.", ""]
    if timings:
        lines += ["Evaluation time per release (40 golden items, answers + judge): " +
                  ", ".join(f"{r} {m} min" for r, m in timings.items()), ""]
    lines += ["| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} | {d.replace('|', '/')} |" for n, ok, d in checks]
    lines += ["", "Gate reports: " + ", ".join(f"[{c}](gate-{c}-vs-r1.md)" for c in ("r2", "r3", "r4")), ""]
    (ROOT / "docs" / "results" / "m3-gate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{passed}/{len(checks)} checks")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
