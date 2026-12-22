"""Make a deliberately STALE snapshot for the gate demo (M3, measure 1).

Stale = the index was built before some labels were added to the corpus: the current snapshot minus
labels for a few drugs the golden set asks about. A release pointing at it should be blocked on
retrieval. Deterministic, so the stale index version is reproducible.
  python scripts/make_stale_snapshot.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "data" / "snapshot"
MISSING = ["dapagliflozin", "ticagrelor", "colchicine", "voriconazole"]  # golden g14, g16, g15, g22

lines = (SNAP / "labels.jsonl").read_text(encoding="utf-8").splitlines()
keep = [l for l in lines if l.strip() and json.loads(l)["generic_name"].lower() not in MISSING]
out = SNAP / "labels-stale.jsonl"
out.write_bytes(("\n".join(keep) + "\n").encode("utf-8"))
print(f"wrote {len(keep)} of {len(lines)} labels, sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
