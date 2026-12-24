import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def call(name):
    return {"content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": name, "arguments": "{}"}}]}


def test_splits_are_disjoint_hard_first_and_keep_other_families_on_the_sft_side(tmp_path):
    """Two envs of four train conversations each, plus two conversations GRPO never uses; conversation h<i> fails every step, e<i> solves them."""
    rows, slices, rates = [], [], []
    for env in ("env_a", "env_b"):
        for kind in ("h", "e"):
            for i in range(2):
                c = f"{kind}{i}{env[-1]}"
                rows.append({"id": f"{c}:s0:t1", "messages": [{"role": "user", "content": "x" * 50}], "tools": [], "supervise": [1],
                             "tags": {"family": "mt_state", "envs": [env], "arm": "AB"[i]}})
                for m in (1, 3):
                    slices.append({"id": f"{c}:s0:t1:m{m}", "messages": [], "tools": [], "reference": call("right")})
                    rates.append({"id": f"{c}:s0:t1:m{m}", "replies": [call("wrong" if kind == "h" else "right")] * 8})
    for c, family in (("w0", "web_search"), ("s0", "single_turn")):
        rows.append({"id": f"{c}:s0:t1", "messages": [{"role": "user", "content": "y"}], "tools": [], "supervise": [1],
                     "tags": {"family": family, "envs": ["env_c"]}})
    for name, items in (("rows", rows), ("slices", slices), ("rates", rates)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "sft_splits.py"), "--rows", str(tmp_path / "rows.jsonl"), "--slices", str(tmp_path / "slices.jsonl"),
                    "--rates", str(tmp_path / "rates.jsonl"), "--out", str(tmp_path / "out")], check=True, capture_output=True)
    read = lambda split, name: set((tmp_path / "out" / split / name).read_text().split())
    for split in ("unsolvable", "random", "families"):
        assert not read(split, "sft_conversations.txt") & read(split, "grpo_conversations.txt")
        assert {"w0", "s0"} <= read(split, "sft_conversations.txt")
    assert read("unsolvable", "sft_conversations.txt") - {"w0", "s0"} == {"h0a", "h1a", "h0b", "h1b"}
    assert read("unsolvable", "grpo_slice_ids.txt") == {f"e{i}{e}:s0:t1:m{m}" for i in range(2) for e in "ab" for m in (1, 3)}
    assert read("families", "sft_conversations.txt") == {"w0", "s0"} and len(read("families", "grpo_conversations.txt")) == 8
    random_sft = read("random", "sft_conversations.txt") - {"w0", "s0"}
    assert len(random_sft) == 4 and all(sum(c.endswith(e) for c in random_sft) == 2 for e in "ab")      # half of each env


def test_without_rates_only_random_and_families_are_built_and_random_is_the_same(tmp_path):
    rows = [{"id": f"c{i}:s0:t1", "messages": [{"role": "user", "content": "x"}], "tools": [], "supervise": [1],
             "tags": {"family": "mt_state", "envs": [f"env_{i % 2}"], "arm": "A"}} for i in range(8)]
    slices = [{"id": f"c{i}:s0:t1:m1", "messages": [], "tools": [], "reference": call("x")} for i in range(8)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (tmp_path / "slices.jsonl").write_text("".join(json.dumps(x) + "\n" for x in slices))
    for out in ("a", "b"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "sft_splits.py"), "--rows", str(tmp_path / "rows.jsonl"), "--slices", str(tmp_path / "slices.jsonl"),
                        "--out", str(tmp_path / out)], check=True, capture_output=True)
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["families", "random", "summary.json"]
    assert (tmp_path / "a" / "random" / "sft_conversations.txt").read_text() == (tmp_path / "b" / "random" / "sft_conversations.txt").read_text()
    assert len((tmp_path / "a" / "random" / "grpo_conversations.txt").read_text().split()) == 4
