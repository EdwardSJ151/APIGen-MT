"""The memory family end to end on the real Mem0 and Redis envs, with a scripted teacher and a scripted model:
facts told in narration turns must be found in the env state (non-ASCII ones too), and recall turns are scored from the answer."""

import json
import random
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))

import v1_acceptance as acc  # noqa: E402
import v1_memory as vm  # noqa: E402
from v1_envs import load_config, multistep_root  # noqa: E402

CONFIG = load_config()
ROOT = multistep_root(CONFIG)
RUNS = SRC.parent / CONFIG["runs_dir"]
ENVS = ("a013_mem0", "a031_redis")
ready = all((RUNS / "probe" / f"{e}.json").exists() and (RUNS / "conglomerates" / f"{e}.json").exists() for e in ENVS) and (ROOT / "envs" / "a013_mem0").exists()
pytestmark = pytest.mark.skipif(not ready, reason="probe and conglomerate output or the env repo is missing")

FACTS = [("pet", "I have a dog called Biscuit.", "Biscuit"), ("city", "I live in Gdańsk.", "Gdańsk"), ("job", "I work as a baker at Moinho.", "Moinho"),
         ("car", "I drive a blue Fiat Panda.", "Fiat Panda"), ("sister", "My sister Marta turns forty in May.", "Marta"), ("hobby", "I play the cello every Sunday.", "cello"),
         ("allergy", "I am allergic to walnuts.", "walnuts"), ("phone", "My number ends in 4471.", "4471")]


def after(text, marker):
    return json.JSONDecoder().raw_decode(text[text.index(marker) + len(marker):].lstrip())[0]


class ScriptedTeacher:
    model = "scripted"

    def __call__(self, messages, **options):
        body = messages[-1]["content"]
        if "Invent a person" in body:
            return {"content": json.dumps({"facts": [{"topic": t, "text": x, "anchor": a} for t, x, a in FACTS],
                                           "updates": [{"topic": "city", "old_anchor": "Gdańsk", "new_anchor": "Lisbon", "text": "I moved to Lisbon last month."}]})}
        if "spelled exactly:" in body:
            return {"content": json.dumps({"messages": [" ".join(i["text"] for i in after(body, "spelled exactly:"))]})}
        if "one short question per item" in body:
            return {"content": json.dumps({"questions": [f"What do I remember about topic {i}?" for i in range(len(after(body, "Items:")))]})}
        return {"content": "{}"}


class ScriptedModel:
    def __init__(self, bp, env):
        self.bp, self.env = bp, env

    def __call__(self, messages, tools=None, **options):
        last = max(i for i, m in enumerate(messages) if m["role"] == "user")
        user, fresh = messages[last]["content"], not any(m["role"] == "assistant" for m in messages[last + 1:])
        turn = next(t for t in self.bp["turns"] if t["user_text"] == user)
        if turn["expected_behavior"] == "store":
            if not fresh:
                return {"content": "Saved."}
            call = ("add_memory_memories_post", {"messages": [{"role": "user", "content": user}], "user_id": self.bp["scope"]}) if self.env == "a013_mem0" \
                else ("set", {"key": f"{self.bp['scope']}:{abs(hash(user)) % 10000}", "value": user})
            return {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": call[0], "arguments": json.dumps(call[1])}}]}
        return {"content": "It is " + ", ".join(turn["answer_facts"])}


def build(env_id):
    probes = {e: json.loads((RUNS / "probe" / f"{e}.json").read_text()) for e in ENVS}
    congs = {e: json.loads((RUNS / "conglomerates" / f"{e}.json").read_text()) for e in ENVS}
    bp, reason = vm.construct_memory(ScriptedTeacher(), ROOT, CONFIG, probes, congs, env_id, random.Random(2), 2)
    assert bp is not None, reason
    return bp


@pytest.mark.parametrize("env_id", ENVS)
def test_stored_facts_are_found_in_the_state_and_recall_is_scored(env_id):
    bp = build(env_id)
    episode = acc.rollout(ScriptedModel(bp, env_id), ROOT, bp)
    verdict = acc.score(bp, episode)
    assert verdict["ok"], verdict
    assert any(turn.get("stored", {}).get("Gdańsk") for turn in episode["turns"])      # the non-ASCII anchor was found in the stored text


@pytest.mark.parametrize("env_id", ENVS)
def test_a_model_that_stores_nothing_fails_the_store_turns(env_id):
    bp = build(env_id)

    class Forgetful(ScriptedModel):
        def __call__(self, messages, tools=None, **options):
            return {"content": "Noted."}

    verdict = acc.score(bp, acc.rollout(Forgetful(bp, env_id), ROOT, bp))
    assert not verdict["ok"] and not verdict["turns"][0]["ok"]
