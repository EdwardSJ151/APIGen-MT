"""The prompt sets of arms A and C (the refilled pools of the local runs armA_r and armC_r, local_queue13.sh: each arm's 532 + 1,160 new kept prompts,
1,692 each, L3's pool size), added to the head of the v2-nomw training bundle and tagged, for the seeds jobs of multistep-tool/sauron
(final_seeds_armA.yaml, final_seeds_armC.yaml). Every other file stays as it is. The branch's later fixes, the placeholder edits of 2026-12-28
(scripts/contamination/decontaminate_edits.py) and the Letta reply edits (scripts/letta_reply_fix.py), are applied to the pools as to the other
prompt sets; on 2026-12-29 they change no arm prompt.
  prompts/armA_r.jsonl, prompts/armC_r.jsonl

    python scripts/final_bundle_arms.py --out <empty dir> [--upload]
"""
import argparse
import json
import os
import sys
from pathlib import Path

from final_bundle import REPO, RUNS, sha256

sys.path.insert(0, str(Path(__file__).resolve().parent / "contamination"))
import decontaminate_edits  # noqa: E402
import letta_reply_fix  # noqa: E402

BRANCH = "v2-nomw"
ARMS = {"armA_r": RUNS / "local_kl" / "refill" / "armA_r_prompts.jsonl", "armC_r": RUNS / "local_kl" / "refill" / "armC_r_prompts.jsonl"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--tag", default="v2-nomw-arms-2026-12-29")
    options = parser.parse_args()
    out = Path(options.out)
    (out / "prompts").mkdir(parents=True)
    from dotenv import dotenv_values
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    token = os.environ.get("HF_TOKEN") or dotenv_values(Path(__file__).resolve().parents[2] / "multistep-tool" / ".env")["HF_TOKEN"]
    api = HfApi(token=token)
    head = next(b.target_commit for b in api.list_repo_refs(REPO, repo_type="dataset").branches if b.name == BRANCH)
    manifest = json.loads(Path(hf_hub_download(REPO, "MANIFEST.json", repo_type="dataset", revision=head, token=token)).read_text())
    letta = letta_reply_fix.load_edits()
    for name, source in ARMS.items():
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        assert len(rows) == 1692 and len({r["id"] for r in rows}) == 1692 and all({"id", "messages", "tools", "reference"} <= set(r) for r in rows), name
        assert f"prompts/{name}.jsonl" not in manifest["files"], f"{name} is already in the bundle"
        target = out / "prompts" / f"{name}.jsonl"
        lines, edited = [], 0
        for line in source.read_text().splitlines(keepends=True):
            conv = decontaminate_edits.conv_of_line(line)
            new = decontaminate_edits.substitute(line, conv)[0] if conv else line
            convs = letta_reply_fix.convs_of(new, letta)
            new = letta_reply_fix.edited_line(new, letta, convs)[0] if convs else new
            edited += new != line
            lines.append(new)
        target.write_text("".join(lines))
        assert all(decontaminate_edits.substitute(l, c)[1] == 0 for l in lines if (c := decontaminate_edits.conv_of_line(l)))
        print(name, "lines edited:", edited)
        manifest["files"][f"prompts/{name}.jsonl"] = {"sha256": sha256(target), "bytes": target.stat().st_size, "lines": len(rows)}
    manifest["arm_prompts"] = {n: f"local run {n} (APIGen-MT/scripts/local_train/local_queue13.sh): the arm's 532 + 1,160 new kept prompts" for n in ARMS}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print({n: manifest["files"][f"prompts/{n}.jsonl"] for n in ARMS})
    if options.upload:
        ops = [CommitOperationAdd(path_in_repo=str(p.relative_to(out)), path_or_fileobj=str(p)) for p in sorted(out.rglob("*")) if p.is_file()]
        info = api.create_commit(REPO, repo_type="dataset", revision=BRANCH, operations=ops, parent_commit=head,
                                 commit_message="Seeds jobs of arms A and C: their refilled prompt sets (1,692 each)")
        api.create_tag(REPO, repo_type="dataset", tag=options.tag, revision=info.oid)
        print("uploaded", info.oid, "tagged", options.tag)


if __name__ == "__main__":
    main()
