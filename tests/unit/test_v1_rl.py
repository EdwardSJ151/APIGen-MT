import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import v1_rl as rl  # noqa: E402

from . import test_v1_pipeline as pipe  # noqa: E402


def verdict(*oks):
    return {"ok": all(oks), "turns": [{"turn": i, "ok": ok, "reasons": []} for i, ok in enumerate(oks, 1)]}


def test_the_reward_is_half_the_share_of_passing_turns_plus_half_for_passing_all():
    assert rl.reward_of(verdict(True, True, True)) == 1.0
    assert rl.reward_of(verdict(False, False)) == 0.0
    assert rl.reward_of(verdict(True, False)) == pytest.approx(0.25)
    assert rl.reward_of(verdict(True, True, False, True)) == pytest.approx(0.375)


def blueprint(id_, family="mt_state", new_session=False):
    return {"id": id_, "family": family, "envs": [{"env_id": "a003_smartcar"}], "turns": [{"user_text": "hi", "new_session": new_session}]}


def test_only_playable_multi_turn_blueprints_become_prompt_rows(tmp_path):
    files = []
    for name, bps in (("a", [blueprint("111111111111"), blueprint("222222222222", "single_turn")]), ("b", [blueprint("333333333333", new_session=True), blueprint("444444444444")])):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps({"blueprint": bp}) for bp in bps))
        files.append(path)
    rows = rl.prompt_rows(rl.blueprints_of(files))
    assert [r["bp_id"] for r in rows] == ["111111111111", "444444444444"]
    assert rows[0] == {"prompt": [{"role": "user", "content": "111111111111"}], "bp_id": "111111111111", "env": "a003_smartcar"}


@pipe.needs_envs
def test_a_model_that_follows_the_reference_earns_the_full_reward_with_no_system_message():
    bp = pipe.smartcar_blueprint()
    episode, verdict_, reward = rl.play(pipe.Scripted(bp), pipe.ROOT, {}, bp, 10**9)
    assert verdict_["ok"] and reward == 1.0
    assert episode["sessions"][0]["messages"][0]["role"] == "user"


@pipe.needs_envs
def test_a_model_that_never_calls_a_tool_earns_little():
    bp = pipe.smartcar_blueprint()
    assert rl.play(pipe.Scripted(bp, "silent"), pipe.ROOT, {}, bp, 10**9)[2] < 0.5


@pipe.needs_envs
def test_the_tool_messages_of_an_episode_carry_the_body_not_the_envelope_of_the_env_session():
    bp = pipe.smartcar_blueprint()
    episode, _, _ = rl.play(pipe.Scripted(bp), pipe.ROOT, {}, bp, 10**9)
    bodies = [json.loads(m["content"]) for m in episode["sessions"][0]["messages"] if m["role"] == "tool"]
    assert bodies and not any(isinstance(b, dict) and b.get("ok") in (True, False) and len(b) == 2 for b in bodies)
    assert all(c["result"]["ok"] in (True, False) for c in episode["calls"])      # the checks still see the envelope


def test_the_call_penalty_counts_calls_beyond_the_reference_and_immediate_repeats_and_is_capped():
    bp = {"turns": [{"expected_calls": [{"tool": "a"}]}, {"expected_calls": []}]}
    call = lambda turn, tool, args: {"turn": turn, "tool": tool, "arguments": args}
    assert rl.call_penalty(bp, {"calls": [call(1, "a", {"x": 1})]}) == 0.0
    assert rl.call_penalty(bp, {"calls": [call(1, "b", {}), call(1, "a", {"x": 1})]}) == pytest.approx(0.05)
    assert rl.call_penalty(bp, {"calls": [call(1, "a", {"x": 1}), call(1, "a", {"x": 1})]}) == pytest.approx(0.35)
    assert rl.call_penalty(bp, {"calls": [call(2, "c", {})] * 4}) == 0.5


def call_msg(*calls):
    return {"content": "", "tool_calls": [{"type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls]}


def test_the_slice_reward_is_one_for_the_same_calls_in_any_order_and_for_a_reply_where_none_is_due():
    ref = call_msg(("a", {"x": 1}), ("b", {"y": "z"}))
    assert rl.slice_reward(ref, call_msg(("b", {"y": "z"}), ("a", {"x": 1}))) == 1.0
    assert rl.slice_reward({"content": "done", "tool_calls": []}, {"content": "All set.", "tool_calls": []}) == 1.0
    assert rl.slice_reward({"content": "done", "tool_calls": []}, call_msg(("a", {}))) == 0.0
    assert rl.slice_reward(ref, {"content": "I can't", "tool_calls": []}) == 0.0


def test_the_slice_reward_gives_capped_partial_credit_and_penalises_extra_calls():
    ref = call_msg(("a", {"x": 1, "note": "send the report today"}))
    close = rl.slice_reward(ref, call_msg(("a", {"x": 1, "note": "send report today"})))
    wrong_value = rl.slice_reward(ref, call_msg(("a", {"x": 2, "note": "other"})))
    wrong_name = rl.slice_reward(ref, call_msg(("b", {"x": 1})))
    assert 0.4 < close <= 0.5 and 0 < wrong_value < close and wrong_name == 0.0
    assert rl.slice_reward(ref, call_msg(("a", {"x": 1, "note": "send the report today"}), ("c", {}))) < 0.5


def test_slices_cover_every_supervised_assistant_message():
    row = {"id": "r", "tools": [], "supervise": [1, 3], "messages": [{"role": "user", "content": "u"}, call_msg(("a", {})) | {"role": "assistant"},
           {"role": "tool", "content": "{}"}, {"role": "assistant", "content": "done"}]}
    slices = rl.slices_of([row])
    assert [s["id"] for s in slices] == ["r:m1", "r:m3"] and len(slices[1]["messages"]) == 3 and slices[1]["reference"]["content"] == "done"


def test_a_text_reply_must_do_what_the_text_reference_does():
    answer = {"content": "Your order 12 shipped on May 3.", "tool_calls": []}
    question = {"content": "Which account should I use for the transfer?", "tool_calls": []}
    assert rl.slice_reward(answer, {"content": "Order 12 shipped May 3.", "tool_calls": []}) == 1.0
    assert rl.slice_reward(answer, {"content": "I found it. Would you like me to proceed with anything else? Please confirm.", "tool_calls": []}) == 0.0
    assert rl.slice_reward(question, {"content": "Which account do you want to send it from?", "tool_calls": []}) == 1.0
    assert rl.slice_reward(question, {"content": "Done, I sent it from your main account.", "tool_calls": []}) == 0.2
    assert rl.slice_reward(answer, {"content": "  ", "tool_calls": []}) == 0.0


def test_original_text_reward_is_s_grpo_1s():
    answer = {"content": "Your order 12 shipped on May 3.", "tool_calls": []}
    asks = {"content": "I found it. Would you like me to proceed? Please confirm.", "tool_calls": []}
    assert rl.slice_reward(answer, asks, "original") == 1.0          # S-GRPO 1 (2026-12-18): any reply without a call
    assert rl.slice_reward(answer, {"content": "", "tool_calls": []}, "original") == 1.0
    assert rl.slice_reward(answer, asks) == 0.0                      # the default stays the strict rule
