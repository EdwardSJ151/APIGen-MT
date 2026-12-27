"""The data the final-model jobs add to the v2-nomw training bundle (multistep-tool/sauron/final_queue.py), uploaded to the branch v2-nomw of the
private dataset repo with an updated MANIFEST.json, and tagged. Adds:
  prompts/L3_4b.jsonl   the prompts of the local run L3 (filtered with base Qwen3.5-4B, plus recovery slices; runs/v1/local_kl/L3_prompts_all.jsonl)
  prompts/L3_9b.jsonl   the same pool and rule filtered with base Qwen3.5-9B (runs/v1/local_kl/L3_9b_prompts.jsonl)
  sft/dft_row_ids.txt   the ids of 5,000 rows (seed 0) of the bundle's sft/rows.jsonl, none from a conversation of either prompt set, so SFT and GRPO
                        never share one (ids only: the rows are in the bundle already, and the private quota is small)

    python scripts/final_bundle.py --out <empty dir> [--upload --tag v2-nomw-final-2026-12-27]
"""
import argparse
import hashlib
import json
import os
import random
import shutil
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs" / "v1"
REPO, BRANCH, BASE_TAG = "EdwardSJ151/cemig-tooluse-v1-train", "v2-nomw", "v2-nomw-2026-12-25"
ROWS = RUNS / "clean_v2" / "train" / "sft_rows_nomw.jsonl"      # the bundle's sft/rows.jsonl at BASE_TAG (same sha256, checked below)
PROMPTS = {"L3_4b": RUNS / "local_kl" / "L3_prompts_all.jsonl", "L3_9b": RUNS / "local_kl" / "L3_9b_prompts.jsonl"}
DFT_ROWS = 5000


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def conversation(row_id):
    return row_id.split(":", 1)[0].split("~", 1)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--tag", default="v2-nomw-final-2026-12-27")
    options = parser.parse_args()
    out = Path(options.out)
    (out / "prompts").mkdir(parents=True)
    (out / "sft").mkdir()
    from dotenv import dotenv_values
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    token = os.environ.get("HF_TOKEN") or dotenv_values(Path(__file__).resolve().parents[2] / "multistep-tool" / ".env")["HF_TOKEN"]
    manifest = json.loads(Path(hf_hub_download(REPO, "MANIFEST.json", repo_type="dataset", revision=BASE_TAG, token=token)).read_text())
    assert sha256(ROWS) == manifest["files"]["sft/rows.jsonl"]["sha256"], "the local SFT rows are not the bundle's"

    used = set()
    for name, source in PROMPTS.items():
        lines = source.read_text().splitlines()
        ids = [json.loads(line)["id"] for line in lines]
        assert len(ids) == len(set(ids)) and len(ids) >= 200, (name, len(ids))
        used |= {conversation(i) for i in ids}
        shutil.copyfile(source, out / "prompts" / f"{name}.jsonl")
    if len({sha256(p) for p in PROMPTS.values()}) < len(PROMPTS):
        raise SystemExit("two prompt sets are the same file: the 9B filter has not written its own")
    rows = [line for line in ROWS.read_text().splitlines() if conversation(json.loads(line)["id"]) not in used]
    random.Random(0).shuffle(rows)
    (out / "sft" / "dft_row_ids.txt").write_text("".join(json.loads(line)["id"] + "\n" for line in rows[:DFT_ROWS]))
    added = {}
    for path in sorted(p for p in out.rglob("*") if p.suffix in (".jsonl", ".txt")):
        name = str(path.relative_to(out))
        added[name] = {"sha256": sha256(path), "bytes": path.stat().st_size, "lines": sum(1 for _ in open(path))}
    left = {conversation(i) for i in (out / "sft" / "dft_row_ids.txt").read_text().split()}
    assert not left & used
    manifest["files"].update(added)
    manifest["final_jobs"] = {"added": sorted(added), "sft_rows_left_after_excluding_prompt_conversations": len(rows),
                              "prompt_conversations": len(used), "dft_rows": min(DFT_ROWS, len(rows)), "seed": 0}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["final_jobs"]), {k: v["lines"] for k, v in added.items()})
    if options.upload:
        api = HfApi(token=token)
        ops = [CommitOperationAdd(path_in_repo=str(p.relative_to(out)), path_or_fileobj=str(p)) for p in sorted(out.rglob("*")) if p.is_file()]
        info = api.create_commit(REPO, repo_type="dataset", revision=BRANCH, operations=ops,
                                 commit_message="Final-model jobs: L3 prompt sets for 4B and 9B, and the DFT rows")
        api.create_tag(REPO, repo_type="dataset", tag=options.tag, revision=info.oid)
        print("uploaded", info.oid, "tagged", options.tag)


if __name__ == "__main__":
    main()
