"""The dataset of the 48 h training job, as one folder for a private Hugging Face dataset repo (docs/training-job-plan.md section 1).

    python scripts/train_bundle.py build --out <dir>       copies the files, writes MANIFEST.json (counts, sha256, commits) and README.md
    python scripts/train_bundle.py scan --out <dir>        secret scan with the provider patterns of the env uploads (envs/web_corpus/builders/redact.py):
                                                           prints each hit masked, with the file, the pattern and the text around it
    python scripts/train_bundle.py verify --out <dir>      checks every file against MANIFEST.json (the job runs this after the download)

Layout: episodes/<c2|c3|c4>/<arm>/<env>/episodes.jsonl and episodes/shared/<family>/<env>/episodes.jsonl (the cleaned set); splits/{train,val,heldout}.jsonl
(GRPO blueprints, Mem0 left out); slices/train.jsonl (single-reply prompts within 32,768 tokens) and its counts; sft/rows.jsonl (SFT rows: the train split,
Mem0 and the shared families).
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs" / "v1"
ENV_REPO = Path(__file__).resolve().parents[2] / "multistep-tool"
SOURCES = {
    "splits/train.jsonl": RUNS / "rl_split_v2" / "train.jsonl",
    "splits/val.jsonl": RUNS / "rl_split_v2" / "val.jsonl",
    "splits/heldout.jsonl": RUNS / "rl_split_v2" / "heldout.jsonl",
    "slices/train.jsonl": RUNS / "rl_slices_v2.jsonl",
    "slices/train.counts.json": RUNS / "rl_slices_v2.jsonl.counts.json",
    "slices/train.tokens.jsonl": RUNS / "rl_slices_v2.jsonl.tokens.jsonl",
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def commit(repo):
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def build(out, sft_rows):
    out.mkdir(parents=True, exist_ok=True)
    for source in sorted((RUNS / "clean").glob("c*/[ABC]/*/episodes.jsonl")) + sorted((RUNS / "clean").glob("shared/*/*/episodes.jsonl")):
        target = out / "episodes" / source.relative_to(RUNS / "clean")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name, source in {**SOURCES, "sft/rows.jsonl": Path(sft_rows)}.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / name)
    files = {}
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("MANIFEST.json", "README.md") and ".cache" not in p.parts):
        lines = sum(1 for _ in open(path)) if path.suffix == ".jsonl" else None
        files[str(path.relative_to(out))] = {"sha256": sha256(path), "bytes": path.stat().st_size, "lines": lines}
    manifest = {"name": "v1 training data (cleaned, 2026-12-22)", "commits": {"APIGen-MT": commit(RUNS.parents[1]), "multistep-tool": commit(ENV_REPO)},
                "cleaning": "APIGen-MT docs/decision-log.md section M (items 1-12)", "heldout_envs": ["n122_sms77", "a016_duffel", "a003_smartcar"],
                "mem0": "SFT only: in episodes/ and sft/, not in splits/ or slices/", "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    (out / "README.md").write_text(README)
    print(json.dumps({"files": len(files), "bytes": sum(f["bytes"] for f in files.values())}))


def scan(out):
    sys.path.insert(0, str(ENV_REPO))
    from envs.web_corpus.builders.redact import PATTERNS
    hits = 0
    for path in sorted(p for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts):
        with open(path, errors="replace") as f:
            for number, line in enumerate(f, 1):
                for name, pattern, group, accept in PATTERNS:
                    for match in pattern.finditer(line):
                        secret = match.group(group)
                        if accept and not accept(secret):
                            continue
                        hits += 1
                        start, end = match.span(group)
                        context = line[max(0, start - 60):start] + secret[:4] + "…" + line[end:end + 30]
                        print(f"{path.relative_to(out)}:{number} {name} | {context!r}")
    print(f"{hits} hits")


def verify(out):
    manifest = json.loads((out / "MANIFEST.json").read_text())
    bad = [name for name, f in manifest["files"].items() if not (out / name).exists() or sha256(out / name) != f["sha256"]]
    if bad:
        raise SystemExit(f"files missing or changed: {bad[:10]}")
    print(f"{len(manifest['files'])} files match MANIFEST.json")


README = """# v1 training data (private)

Cleaned multi-turn tool-use episodes over simulated product envs (arms A, B, C), the shared families (single-turn, abstention, memory, web search),
and the files the 48 h training job reads. Built by APIGen-MT `scripts/train_bundle.py`; see MANIFEST.json for counts, hashes and the commits.

- `episodes/`: the cleaned episodes (decision-log section M of APIGen-MT).
- `splits/`: GRPO blueprints, train / val (5% of each train env) / heldout (envs n122_sms77, a016_duffel, a003_smartcar). Mem0 is not in them.
- `slices/train.jsonl`: one single-reply prompt per assistant message of the train split, prompt + 1,024 answer tokens within 32,768 tokens.
- `sft/rows.jsonl`: SFT rows (every assistant message supervised): the train split, Mem0's episodes and the shared families.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "scan", "verify"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--sft-rows", help="build: the SFT rows file")
    options = parser.parse_args()
    out = Path(options.out)
    {"build": lambda: build(out, options.sft_rows), "scan": lambda: scan(out), "verify": lambda: verify(out)}[options.command]()


if __name__ == "__main__":
    main()
