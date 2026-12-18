import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import v1_families as fam  # noqa: E402
import v1_ledger as L  # noqa: E402
import v1_memory as vm  # noqa: E402
import pytest  # noqa: E402

from . import test_v1_memory_plumbing as mp  # noqa: E402


def test_picks_go_to_the_least_used_first_and_each_slot_gets_its_own(tmp_path):
    ledger = L.Ledger(tmp_path)
    ledger.note("c", 0, "g0", {"a", "b"})
    ledger.note("c", 1, "g1", {"a"})
    ledger.merge()
    picks = [ledger.scope("c", slot, 5).pick(["a", "b", "c", "d"]) for slot in range(4)]
    assert set(picks[:2]) == {"c", "d"} and picks[2] == "b" and picks[3] == "a"                  # usage: a 2, b 1, c and d 0
    assert picks == [ledger.scope("c", slot, 9).pick(["d", "c", "b", "a"]) for slot in range(4)]  # the same order whatever the input order


def test_a_round_sees_only_what_was_merged_before_it_and_merging_follows_the_attempt_number(tmp_path):
    ledger = L.Ledger(tmp_path)
    before = ledger.scope("c", 0, 1)
    ledger.note("c", 7, "late goal", {"x"})
    ledger.note("c", 3, "early goal", {"y"})
    assert ledger.scope("c").goals() == []
    ledger.merge()
    assert ledger.scope("c").goals() == ["early goal", "late goal"]
    assert before.goals() == []


def test_the_ledger_survives_a_resume_and_keeps_counting_rounds(tmp_path):
    first = L.Ledger(tmp_path)
    first.note("c", 0, "g", {"x"}, "k")
    first.merge()
    again = L.Ledger(tmp_path)
    scope = again.scope("c")
    assert scope.goals() == ["g"] and scope.keys == {"k"} and again.round == 1


def test_a_goal_is_too_close_when_its_words_overlap(tmp_path):
    ledger = L.Ledger(tmp_path)
    ledger.note("c", 0, "Create a Jira project and add a component", {"x"})
    ledger.merge()
    scope = ledger.scope("c")
    assert scope.too_close("Create a project and add a component to Jira", 0.5)
    assert scope.too_close("List every dashboard and its owner", 0.5) is None


def test_the_same_calls_are_never_drawn_twice(tmp_path):
    ledger = L.Ledger(tmp_path)
    calls = [{"tool": "t", "args": {"a": 1}}, {"tool": "u", "args": {}}]
    assert fam.claim(ledger.scope("c"), calls)
    ledger.merge()
    assert not fam.claim(ledger.scope("c"), list(reversed(calls)))
    assert fam.claim(ledger.scope("c"), [{"tool": "t", "args": {"a": 2}}])
    assert fam.claim(None, calls)


@pytest.mark.skipif(not mp.ready, reason="probe and conglomerate output or the env repo is missing")
def test_a_memory_sheet_that_repeats_earlier_anchors_is_retired(tmp_path):
    env_id = mp.ENVS[0]
    probes = {e: json.loads((mp.RUNS / "probe" / f"{e}.json").read_text()) for e in mp.ENVS}
    congs = {e: json.loads((mp.RUNS / "conglomerates" / f"{e}.json").read_text()) for e in mp.ENVS}
    ledger = L.Ledger(tmp_path)
    ledger.note(f"memory:{env_id}", 0, items={vm.norm(a) for _, _, a in mp.FACTS})
    ledger.merge()
    bp, reason = vm.construct_memory(mp.ScriptedTeacher(), mp.ROOT, mp.CONFIG, probes, congs, env_id, random.Random(2), 2, scope=ledger.scope(f"memory:{env_id}"), overlap=3)
    assert bp is None and "anchors" in reason


def test_a_world_with_number_and_text_ids_of_one_kind_can_be_instantiated():
    import v1_deps
    steps = [{"tool": "get_message", "args": {"id": {"$world": "message", "default": 1}}}]
    out = v1_deps.instantiate(steps, {"message": [3, "abc", 12]}, random.Random(0))
    assert out[0]["args"]["id"] in (3, "abc", 12)
    assert v1_deps.instantiate(steps, {"message": [3, "abc", 12]}, random.Random(0)) == out
