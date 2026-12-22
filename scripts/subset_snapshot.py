"""Cut the 300-label snapshot down to a smaller, still-pinned one, so the index builds in reasonable time on CPU.

Why: on this laptop (CPU only) embedding all 300 labels took hours (ADR 0001). 150 labels keeps the
experiment honest while making a full rebuild something you can run in one sitting.

Deterministic: the drugs the scenarios ask about are always kept, the rest are chosen by the SHA-256 of
their set_id (a stable shuffle, not "the first 150", which would follow the API's sort order). The output
is sorted by set_id like get-data.ps1 does, and SNAPSHOT.json records the parent file's hash.

  python scripts/subset_snapshot.py            # 150 labels from data/snapshot/labels-300.jsonl
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "data" / "snapshot"
# Asked about by scenarios/m1_baseline.py and the golden set: must be in the corpus.
REQUIRED = [
    "amiodarone hydrochloride", "metformin hydrochloride", "rosuvastatin calcium", "amoxicillin",
    "lisinopril", "paroxetine hydrochloride", "gabapentin", "levothyroxine sodium",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=int, default=150)
    p.add_argument("--source", type=Path, default=SNAP / "labels-300.jsonl")
    args = p.parse_args()

    raw = args.source.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    by_name = {r["generic_name"].lower(): r for r in rows}
    missing = [n for n in REQUIRED if n not in by_name]
    if missing:
        raise SystemExit(f"required drugs not in the source snapshot: {missing}")
    keep = {by_name[n]["set_id"]: by_name[n] for n in REQUIRED}
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["set_id"].encode()).hexdigest()):
        if len(keep) >= args.labels:
            break
        keep.setdefault(r["set_id"], r)

    out = SNAP / "labels.jsonl"
    lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in sorted(keep.values(), key=lambda r: r["set_id"])]
    out.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))  # \n endings on every OS, so the hash is stable
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    meta = {
        "source": "subset of labels-300.jsonl (openFDA drug label API, CC0 1.0)",
        "parent_sha256": hashlib.sha256(raw).hexdigest(),
        "labels": len(lines), "required": REQUIRED,
        "selection": "required drugs, then the rest by sha256(set_id)",
        "made_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": sha,
    }
    (SNAP / "SNAPSHOT.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} labels, sha256 {sha}")


if __name__ == "__main__":
    main()
