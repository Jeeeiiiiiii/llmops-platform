"""CLI: python -m rag <command>

  pin          --release r1          resolve model digests on this host and write them into the release file
  build-index  --release r1          build the release's index version (no-op if it exists)
  ask          --release r1 "q"      answer one question (logged to the audit table and traced)
  reproduce    <answer-id>           rerun a logged answer under the release it was served by, compare
  eval         --release r1          score the release on eval/golden.yaml (writes eval/runs/r1.jsonl)
  gate         --candidate r2 [--champion r1]
                                     pass / review / fail / inconclusive / invalid vs the champion (or the floors
                                     alone when nothing is live yet); writes docs/results/gate-*.md and .json
  triage       --release r1          every failed case with its cause and owner; writes docs/results/triage-*.md
  promote                            apply promotions/rag.yaml; refused without gate evidence and an approver
  label-export                       write eval/labels/judge-items.csv for a person to label (judge verdicts hidden)
  label-score                        compare the filled-in labels with the judge: Cohen's kappa
"""
import argparse
import json
import sys

import mlflow

from . import calibration, config, evaluate, index, release, store, triage
from .answer import Answerer
from .llm import Ollama


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("pin", "build-index", "ask"):
        s = sub.add_parser(name)
        s.add_argument("--release", required=True)
        if name == "ask":
            s.add_argument("question")
    r = sub.add_parser("reproduce")
    r.add_argument("answer_id")
    e = sub.add_parser("eval")
    e.add_argument("--release", required=True)
    t = sub.add_parser("triage")
    t.add_argument("--release", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--candidate", required=True)
    g.add_argument("--champion", help="default: the release currently live, if any")
    for name in ("promote", "label-export", "label-score"):
        sub.add_parser(name)
    args = p.parse_args(argv)
    settings = config.load()
    if args.cmd == "triage":                   # reads files only, so it works while the services are down
        golden, rel = evaluate.load_golden(), release.find(settings.releases_dir, args.release)
        try:
            rows = evaluate.load_run(args.release)
        except FileNotFoundError:              # the runner never started or didn't finish: that needs an owner too
            rows = []
        result = triage.triage(golden, rows, triage.load_corpus(settings.snapshot), triage.load_owners(),
                               evaluate.run_problems(rows, golden, rel))
        md = triage.markdown(args.release, evaluate.golden_sha(golden), result)
        out = config.REPO_ROOT / "docs" / "results" / f"triage-{args.release}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(md)
        return 1 if result["cases"] or result["problems"] else 0
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment("rag-answers")

    if args.cmd == "pin":
        rel = release.find(settings.releases_dir, args.release)
        o = Ollama(settings.ollama_url)
        g, e = o.digest(rel.generator_model), o.digest(rel.embed_model)
        release.pin_digests(rel.path, g, e)
        print(f"pinned {rel.generator_model} {g[:12]}, {rel.embed_model} {e[:12]} in {rel.path.name}")
    elif args.cmd == "build-index":
        rel = release.find(settings.releases_dir, args.release)
        print(json.dumps(index.build(settings, rel)))
    elif args.cmd == "ask":
        rel = release.find(settings.releases_dir, args.release)
        a = Answerer(settings, rel)
        a.verify_pins()
        out = a.answer(args.question)
        print(json.dumps({"answer_id": out.answer_id, "answer": out.text, "refused": out.refused,
                          "citations": out.citations, "seconds": round(out.seconds, 1)}, indent=2))
    elif args.cmd == "reproduce":
        with store.connect(settings.pg_dsn) as conn:
            logged = store.get_answer(conn, args.answer_id)
        if not logged:
            print(f"no answer {args.answer_id}", file=sys.stderr)
            return 2
        rel = release.find(settings.releases_dir, logged["release_id"])
        problems = []
        if rel.index_version != logged["index_version"]:
            problems.append(f"release file now points at {rel.index_version}, answer used {logged['index_version']}")
        if rel.prompt_sha != logged["prompt_sha"]:
            problems.append(f"prompt changed since: {rel.prompt_sha} vs {logged['prompt_sha']}")
        a = Answerer(settings, rel)
        a.verify_pins()
        again = a.answer(logged["question"], log=False)
        same_text = again.text == logged["answer"]
        same_sources = [c["chunk_id"] for c in again.citations] == [c["chunk_id"] for c in logged["citations"]]
        print(json.dumps({"answer_id": args.answer_id, "release": rel.release, "identical_answer": same_text,
                          "identical_sources": same_sources, "problems": problems}, indent=2))
        return 0 if same_text and same_sources and not problems else 1
    elif args.cmd == "eval":
        rel = release.find(settings.releases_dir, args.release)
        print(evaluate.score_release(settings, rel))
    elif args.cmd == "gate":
        champion = args.champion
        if champion is None:
            with store.connect(settings.pg_dsn) as conn:
                champion = store.current_champion(conn)  # None: first release, held to the floors only
        g = evaluate.gate(release.find(settings.releases_dir, args.candidate),
                          release.find(settings.releases_dir, champion) if champion else None,
                          calibration.is_calibrated(),
                          triage.bad_references(evaluate.load_golden(), triage.load_corpus(settings.snapshot)))
        md = evaluate.report_markdown(g, evaluate.load_run(args.candidate),
                                      evaluate.load_run(champion) if champion else None)
        out = config.REPO_ROOT / "docs" / "results" / evaluate.report_name(args.candidate, champion)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(g, indent=2) + "\n", encoding="utf-8")
        out.with_suffix(".md").write_text(md, encoding="utf-8")
        print(md)
        return {"pass": 0, "fail": 1, "review": 3, "inconclusive": 4, "invalid": 5}[g["outcome"]]
    elif args.cmd == "promote":
        from .promote import promote
        ok, message = promote(settings)
        print(message, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1
    elif args.cmd == "label-export":
        print(calibration.export())
    elif args.cmd == "label-score":
        print(json.dumps(calibration.score(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
