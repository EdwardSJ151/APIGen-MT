"""The DFT rows of the SFT+GRPO reruns (multistep-tool/sauron/final_queue.py, DFT_ROWS_FILE), added to the v2-nomw training bundle on top of the tag
v2-nomw-final-2026-12-27 and tagged. GRPO keeps v2-nomw's prompt sets; the warm-up's 5,000 rows are drawn (seed 0) from the SFT rows of dataset v2
(the bundle tag v2-2026-12-25: every family, memory and web search included, Mem0 left out), none from a conversation of either prompt set.
The first warm-up drew from v2-nomw's rows, which hold no memory conversation, and lost most of base 4B's memory score (45.4 to 24.1).
  sft/dft_rows_v2.jsonl   the 5,000 rows themselves (the v2 rows are not in this bundle, and the private quota is small)

    python scripts/final_bundle_dftv2.py --out <empty dir> [--upload]
"""
import argparse
import collections
import json
import os
import random
from pathlib import Path

from final_bundle import DFT_ROWS, PROMPTS, REPO, RUNS, conversation, sha256

BRANCH, BASE_TAG, ROWS_TAG = "v2-nomw", "v2-nomw-final-2026-12-27", "v2-2026-12-25"
ROWS = RUNS / "clean_v2" / "train" / "sft_rows.jsonl"      # the bundle's sft/rows.jsonl at ROWS_TAG (same sha256, checked below)


def family(row):
    tags = row["tags"] if isinstance(row["tags"], dict) else __import__("ast").literal_eval(row["tags"])
    return tags.get("family")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--tag", default="v2-nomw-dftv2-2026-12-27")
    options = parser.parse_args()
    out = Path(options.out)
    (out / "sft").mkdir(parents=True)
    from dotenv import dotenv_values
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    token = os.environ.get("HF_TOKEN") or dotenv_values(Path(__file__).resolve().parents[2] / "multistep-tool" / ".env")["HF_TOKEN"]
    read = lambda tag: json.loads(Path(hf_hub_download(REPO, "MANIFEST.json", repo_type="dataset", revision=tag, token=token)).read_text())
    manifest, rows_manifest = read(BASE_TAG), read(ROWS_TAG)
    assert sha256(ROWS) == rows_manifest["files"]["sft/rows.jsonl"]["sha256"], "the local v2 SFT rows are not the bundle's"
    for name, source in PROMPTS.items():      # the prompt sets the jobs train on are the ones of BASE_TAG
        assert sha256(source) == manifest["files"][f"prompts/{name}.jsonl"]["sha256"], name

    used = {conversation(json.loads(line)["id"]) for source in PROMPTS.values() for line in source.read_text().splitlines()}
    rows = [line for line in ROWS.read_text().splitlines() if conversation(json.loads(line)["id"]) not in used]
    random.Random(0).shuffle(rows)
    chosen = rows[:DFT_ROWS]
    assert len(chosen) == DFT_ROWS and not {conversation(json.loads(line)["id"]) for line in chosen} & used
    target = out / "sft" / "dft_rows_v2.jsonl"
    target.write_text("".join(line + "\n" for line in chosen))
    families = collections.Counter(family(json.loads(line)) for line in chosen)
    manifest["files"]["sft/dft_rows_v2.jsonl"] = {"sha256": sha256(target), "bytes": target.stat().st_size, "lines": DFT_ROWS}
    manifest["dft_rows_v2"] = {"source": f"sft/rows.jsonl at {ROWS_TAG}", "rows_left_after_excluding_prompt_conversations": len(rows),
                               "prompt_conversations": len(used), "rows": DFT_ROWS, "seed": 0, "families": dict(families)}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["dft_rows_v2"]), round(target.stat().st_size / 1e6), "MB")
    if options.upload:
        api = HfApi(token=token)
        ops = [CommitOperationAdd(path_in_repo=str(p.relative_to(out)), path_or_fileobj=str(p)) for p in sorted(out.rglob("*")) if p.is_file()]
        info = api.create_commit(REPO, repo_type="dataset", revision=BRANCH, operations=ops,
                                 commit_message="SFT+GRPO reruns: 5,000 DFT rows drawn from dataset v2's SFT rows (memory and web search included)")
        api.create_tag(REPO, repo_type="dataset", tag=options.tag, revision=info.oid)
        print("uploaded", info.oid, "tagged", options.tag)


if __name__ == "__main__":
    main()
