"""The GRPO prompt filters (scripts/slice_frontier.py): spread over servers, refuse to write an empty filter when the server refuses requests."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_frontier():
    spec = importlib.util.spec_from_file_location("slice_frontier", ROOT / "scripts" / "slice_frontier.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slice_line(i):
    call = {"id": "c0", "type": "function", "function": {"name": "get_item", "arguments": json.dumps({"id": i})}}
    return json.dumps({"id": f"bp{i}:s0:t0:m1", "messages": [{"role": "user", "content": f"show item {i}"}], "tools": [],
                       "reference": {"content": "", "tool_calls": [call]}})


class FakeClient:
    """Answers each slice with `solved` correct calls out of k; refuses everything when `refuse` is set."""
    used = {}

    def __init__(self, base_url, api_key, timeout, refuse=False):
        self.base_url, self.refuse = base_url, refuse
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, tools, n, **kwargs):
        FakeClient.used[self.base_url] = FakeClient.used.get(self.base_url, 0) + 1
        if self.refuse:
            import httpx
            import openai
            raise openai.BadRequestError("no tool parser", response=httpx.Response(400, request=httpx.Request("POST", self.base_url)), body=None)
        i = int(messages[0]["content"].split()[-1])
        solved = i % 3      # 0, 1 or 2 of n correct
        def message(right):
            arguments = json.dumps({"id": i if right else -1})
            return SimpleNamespace(message=SimpleNamespace(model_dump=lambda: {"content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "get_item", "arguments": arguments}}]}))
        return SimpleNamespace(choices=[message(j < solved) for j in range(n)])


def run(tmp_path, monkeypatch, refuse=False, servers=("http://a/v1", "http://b/v1")):
    frontier = load_frontier()
    slices = tmp_path / "slices.jsonl"
    slices.write_text("\n".join(slice_line(i) for i in range(30)) + "\n")
    monkeypatch.setattr(frontier, "OpenAI", lambda base_url, api_key, timeout: FakeClient(base_url, api_key, timeout, refuse))
    monkeypatch.setattr(sys, "argv", ["slice_frontier.py", "--slices", str(slices), "--server", *servers, "--k", "4", "--workers", "4",
                                      "--keep-unsolved", "0", "--out", str(tmp_path / "out")])
    FakeClient.used = {}
    frontier.main()
    return tmp_path / "out"


def test_filter_keeps_the_sometimes_solved_slices_and_uses_every_server(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch)
    kept = [json.loads(line)["id"] for line in (out / "slices_strict.jsonl").read_text().splitlines()]
    assert len(kept) == 20 and all(int(k.split(":")[0][2:]) % 3 for k in kept)      # solved 1 or 2 of 4 kept, solved 0 left out
    assert set(FakeClient.used) == {"http://a/v1", "http://b/v1"}
    assert sum(1 for line in (out / "pass_rates.jsonl").read_text().splitlines() if json.loads(line)) == 30


def test_filter_fails_instead_of_writing_an_empty_file_when_the_server_refuses(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, refuse=True)
    assert not (tmp_path / "out" / "slices_strict.jsonl").exists()


def load_roles():
    spec = importlib.util.spec_from_file_location("slice_roles", ROOT / "scripts" / "slice_roles.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_slice_roles_mark_the_first_reply_of_decision_and_resume_turns():
    roles = load_roles()
    bp = {"id": "b1", "turns": [{"expected_behavior": "act"}, {"expected_behavior": "ask"}, {"expected_behavior": "act"},
                                {"expected_behavior": "refuse_missing_tool"}, {"expected_behavior": "act", "menu_delta": {"remove": [], "restore": ["t"]}},
                                {"expected_behavior": "act"}]}
    call = {"tool_calls": [{"function": {"name": "t", "arguments": "{}"}}], "content": ""}
    text = {"tool_calls": [], "content": "done"}
    def piece(turn, message, last_role, reference):
        return {"id": f"b1:s0:t{turn}:m{message}", "messages": [{"role": last_role, "content": "x"}], "reference": reference}
    slices = [piece(1, 1, "user", call), piece(1, 3, "tool", text),      # ordinary turn: a call, then a summary
              piece(2, 5, "user", text),                                 # the ask turn
              piece(3, 7, "user", call),                                 # the value is given
              piece(4, 9, "user", text),                                 # the tool is missing
              piece(5, 11, "user", call), piece(5, 13, "tool", text),    # the tool is back
              piece(6, 15, "tool", call)]                                # a later reply of an ordinary turn (its first reply was filtered out)
    found = roles.roles(slices, {"b1": bp})
    assert [found[p["id"]] for p in slices] == ["other", "plain_text", "decision", "resume", "decision", "resume", "plain_text", "other"]


def load_fission():
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("fission_slices", ROOT / "scripts" / "fission_slices.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fission_keeps_only_outstanding_grounded_calls(monkeypatch):
    fission = load_fission()
    call = lambda name, args: {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    messages = [{"role": "user", "content": "rename ticket T-7 to Urgent and close ticket T-9"},
                {"role": "assistant", "content": "", "tool_calls": [call("rename", {"id": "T-7", "title": "Urgnt"})]},
                {"role": "tool", "content": json.dumps({"error": "title not allowed"})},
                {"role": "assistant", "content": "", "tool_calls": [call("rename", {"id": "T-7", "title": "Urgent"})]}]
    rows = [{"id": "b1~fission:s0:t1", "messages": messages, "tools": [{"name": "rename"}], "supervise": [1, 3]}]
    monkeypatch.setattr(fission, "rows_of", lambda root, record: rows)
    bp = {"id": "b1", "turns": [{"expected_behavior": "act", "expected_calls": [
        {"tool": "rename", "resolved_args": {"id": "T-7", "title": "Urgent"}},
        {"tool": "close", "resolved_args": {"id": "T-9"}},
        {"tool": "notify", "resolved_args": {"ticket": "T-11"}}]}]}       # T-11 never appears in what the model saw: not a label
    episode = {"sessions": [{"messages": messages, "turns": [1]}], "turns": [{"tools_visible": None}],
               "calls": [{"turn": 1, "tool": "rename", "arguments": {"id": "T-7", "title": "Urgnt"}, "result": {"ok": False, "error": "title not allowed"}}]}
    from collections import Counter
    counts = Counter()
    out = fission.recovery_slices(None, {"blueprint": bp, "episode": episode}, 2, counts)
    assert len(out) == 1 and out[0]["messages"][-1]["role"] == "tool"
    assert [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in out[0]["reference"]["tool_calls"]] == [
        ("rename", {"id": "T-7", "title": "Urgent"}), ("close", {"id": "T-9"})]
    bp["turns"][0]["expected_behavior"] = "ask"
    assert fission.recovery_slices(None, {"blueprint": bp, "episode": episode}, 2, Counter()) == []
