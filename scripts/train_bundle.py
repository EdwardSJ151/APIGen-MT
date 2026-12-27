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


V2 = RUNS / "clean_v2" / "train"
SOURCES_V2 = {      # dataset v2 (2026-12-25): v1 + the house-cleaning job, repaired after the audit; Mem0 left out for now
    "splits/train.jsonl": V2 / "split" / "train.jsonl",
    "splits/val.jsonl": V2 / "split" / "val.jsonl",
    "splits/heldout.jsonl": V2 / "split" / "heldout.jsonl",
    "slices/train.jsonl": V2 / "slices_v2_all.jsonl",
    "slices/train.counts.json": V2 / "slices_v2_all.jsonl.counts.json",
    "slices/train.tokens.jsonl": V2 / "slices_v2_all.jsonl.tokens.jsonl",
}


def build(out, sft_rows, version="v1", mem0=False, skip=(), drop_new=()):
    out.mkdir(parents=True, exist_ok=True)
    root = RUNS / ("clean" if version == "v1" else "clean_v2")
    # drop_new: these envs keep only v1's conversations (the house-cleaning job's c5 ones go from episodes/, splits/ and slices/)
    dropped = {json.loads(line)["id"] for env in drop_new for p in root.glob(f"c5/*/{env}/episodes.jsonl") for line in open(p)}
    for source in sorted(root.glob("c*/[ABC]/*/episodes.jsonl")) + sorted(root.glob("shared/*/*/episodes.jsonl")):
        if version == "v2" and "a013_mem0" in source.parts and not mem0:      # Mem0 left out of plain v2, as in its SFT rows
            continue
        if source.parts[-4] == "shared" and source.parts[-3] in skip:      # a comparison set without these shared families
            continue
        if source.parts[-4] == "c5" and source.parent.name in drop_new:
            continue
        target = out / "episodes" / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name, source in {**(SOURCES if version == "v1" else SOURCES_V2), "sft/rows.jsonl": Path(sft_rows)}.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        if dropped and name.endswith(".jsonl") and (name.startswith("splits/") or name.startswith("slices/")):
            key = (lambda d: d["blueprint"]["id"]) if name.startswith("splits/") else (lambda d: d["id"].split(":")[0])
            with open(source) as f, open(out / name, "w") as g:
                for line in f:
                    if key(json.loads(line)) not in dropped: g.write(line)
        elif dropped and name == "slices/train.counts.json":
            counts = json.loads(Path(source).read_text()); counts["note"] = f"counts before leaving out the c5 conversations of {', '.join(drop_new)}"
            (out / name).write_text(json.dumps(counts, indent=1))
        else:
            shutil.copyfile(source, out / name)
    files = {}
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("MANIFEST.json", "README.md") and ".cache" not in p.parts):
        lines = sum(1 for _ in open(path)) if path.suffix == ".jsonl" else None
        files[str(path.relative_to(out))] = {"sha256": sha256(path), "bytes": path.stat().st_size, "lines": lines}
    if version == "v1":
        manifest = {"name": "v1 training data (cleaned, 2026-12-22)", "cleaning": "APIGen-MT docs/decision-log.md section M (items 1-12)",
                    "mem0": "SFT only: in episodes/ and sft/, not in splits/ or slices/"}
    else:
        label = "v2 training data (2026-12-25)" + (", with Mem0" if mem0 else "") + (f", without the shared families {', '.join(skip)}" if skip else "") + (f"; {', '.join(drop_new)}: v1's conversations only" if drop_new else "")
        manifest = {"name": label, "cleaning": "APIGen-MT docs/decision-log.md section M (items 1-13) and the memfix2 redo "
                    "(runs/v1/clean_v2/_build/memfix2/TODO.md, rebuild_v2_memfix2.py)",
                    "mem0": "SFT only: in episodes/ and sft/, not in splits/ or slices/" if mem0 else "left out (episodes, splits, slices and sft)",
                    "skipped_families": list(skip), "v1_only_envs": list(drop_new)}
    manifest.update({"commits": {"APIGen-MT": commit(RUNS.parents[1]), "multistep-tool": commit(ENV_REPO)},
                     "heldout_envs": ["n122_sms77", "a016_duffel", "a003_smartcar"], "files": files})
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    readme = README if version == "v1" else README_V2
    if version == "v2" and mem0:
        readme = readme.replace("Mem0 is left out for now.", "Mem0 is in, for SFT only (not in splits/ or slices/).").replace(", the GRPO val/heldout blueprints and Mem0.", " and the GRPO val/heldout blueprints.")
    if skip or drop_new:
        readme += (f"\nComparison set (the memory and web-search content L3 trained with): the shared families {', '.join(skip)} are left out, and "
                   f"{', '.join(drop_new)} keep only v1's conversations (episodes/, splits/, slices/ and sft/). Mem0 is left out.\n")
    (out / "README.md").write_text(readme)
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


README_V2 = """# v2 training data (private)

v1 plus the house-cleaning generation (c5: more envs, memory and web search, arms evened out), cleaned the same way and repaired after the
2026-12-25 audit. Built by APIGen-MT `scripts/train_bundle.py build --version v2`; see MANIFEST.json for counts, hashes and the commits.

- `episodes/`: c2-c5 multi-turn (arms A, B, C) and the shared families (single-turn, abstention, memory Redis + Letta, web search). Mem0 is left out for now.
- `splits/`: GRPO blueprints, train / val / heldout (envs n122_sms77, a016_duffel, a003_smartcar).
- `slices/train.jsonl`: one single-reply prompt per assistant message of the train split, with each prompt's token count; prompt + 1,024 answer tokens within 262,144.
- `sft/rows.jsonl`: SFT rows (every assistant message supervised): the train split and the shared families, without the held-out envs, the GRPO val/heldout blueprints and Mem0.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "scan", "verify"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--sft-rows", help="build: the SFT rows file")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1", help="build: which dataset")
    parser.add_argument("--mem0", action="store_true", help="build v2: include Mem0 (SFT only)")
    parser.add_argument("--skip-families", nargs="*", default=[], help="build v2: shared families to leave out (comparison set)")
    parser.add_argument("--drop-new-envs", nargs="*", default=[], help="build v2: envs that keep only v1's conversations (comparison set)")
    options = parser.parse_args()
    out = Path(options.out)
    {"build": lambda: build(out, options.sft_rows, options.version, options.mem0, tuple(options.skip_families), tuple(options.drop_new_envs)), "scan": lambda: scan(out), "verify": lambda: verify(out)}[options.command]()


if __name__ == "__main__":
    main()
