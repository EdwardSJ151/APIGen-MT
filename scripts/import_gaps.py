"""Merge reviewed gap records (lists of {env, tool, class, evidence, last_error}) into configs/v1_gap_tools.json, the per-tool ledger scripts/v1_gaps.py reads first.

    python scripts/import_gaps.py FILE [FILE ...]

OVERRIDES holds the reviewed corrections to a delegated classification (tool -> (class, why))."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / "configs/v1_gap_tools.json"
OVERRIDES = {
    ("a031_redis", t): ("gated", "removed RediSearch commands: the vendor docs list them without parameters, and the module answers an error for them (docs/a031_redis/tools.md)")
    for t in ("ft_add", "ft_safeadd", "ft_del", "ft_drop", "ft_get", "ft_mget", "ft_cursor_gc")
}


def main(paths):
    ledger = json.loads(TARGET.read_text()) if TARGET.exists() else {}
    for path in paths:
        records = json.loads(Path(path).read_text())
        records = records if isinstance(records, list) else records.get("gaps", records)
        for r in records:
            klass = {"ours_unresolved": "ours"}.get(r["class"], r["class"])
            why = r["evidence"]
            if (r["env"], r["tool"]) in OVERRIDES:
                klass, why = OVERRIDES[(r["env"], r["tool"])]
            ledger.setdefault(r["env"], {})[r["tool"]] = {"class": klass, "why": why[:400], "last_error": (r.get("last_error") or "")[:200]}
    TARGET.write_text(json.dumps(ledger, indent=1))
    print({e: len(v) for e, v in ledger.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
