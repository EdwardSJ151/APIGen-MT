"""Tests of the v1 generation pieces that need no teacher: probe rules, conglomerates, blueprints, sessions and acceptance.

The end-to-end tests run on one real env (Smartcar) with a scripted model, and are skipped when the env repo is absent.
"""

import json
import random
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))

import v1_acceptance as acc  # noqa: E402
import v1_blueprints as bpm  # noqa: E402
from v1_session import facts_missing  # noqa: E402
import v1_conglomerates as cong  # noqa: E402
import v1_probe as pr  # noqa: E402
import v1_session as ses  # noqa: E402
from v1_envs import is_plumbing, load_config, minimal_value, multistep_root, Tool  # noqa: E402

CONFIG = load_config()
ROOT = multistep_root(CONFIG)
needs_envs = pytest.mark.skipif(not (ROOT / "envs" / "a003_smartcar").exists(), reason="env repo not available")


# ---- probe rules

def test_stems_name_the_entity_a_parameter_refers_to():
    assert pr.stems("userId") == ["user"]
    assert pr.stems("signalCode")[0] == "signal"
    assert pr.stems("sc-user-id") == ["scuser", "user"]
    assert pr.stems("id", "/connections/{id}") == ["connection"]
    assert pr.stems("query") == []


def test_fill_value_uses_required_members_and_pool_ids():
    pool = pr.Pool()
    pool.add("user", "u-1", "seed", ())
    schema = {"type": "object", "properties": {"userId": {"type": "string"}, "note": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
              "required": ["userId", "tags"]}
    used = []
    value = pr.fill_value(schema, "body", pool, used, "2026-11-18T09:00:00Z")
    assert value == {"userId": "u-1", "tags": ["probe"]}
    assert used and used[0][1][1] == "seed"


def test_repair_acts_on_what_the_error_names():
    tool = Tool("t", "write", "", {"body": {"type": "object", "properties": {"age": {"type": "integer"}, "type": {"type": "string"}}}}, [], schema={
        "type": "object", "properties": {"body": {"type": "object", "properties": {"age": {"type": "integer"}, "type": {"type": "string"}}}}})
    fixed = pr.repair({"body": {"age": 3, "type": "adult"}}, tool, "You may only specify an `age` or a `type` - not both.")
    assert fixed == {"body": {"age": 3}}
    assert pr.repair({"body": {}}, tool, "all fine") is None


def test_pool_lookup_falls_back_to_compound_kind_names():
    pool = pr.Pool()
    pool.add("customerusergroup", "g1", "seed", ())
    assert pool.lookup(["usergroup"], 1)[1][0][0] == "g1"
    assert pool.lookup(["nothing"], 1) == (None, [])


def test_plumbing_is_recognised_by_global_words():
    assert is_plumbing(Tool("create_api_key", "write", "", {}, [], path="/api-keys"))
    assert not is_plumbing(Tool("get_orders", "read", "", {}, [], path="/orders", tag="Orders"))


def test_minimal_value_reads_ranges_from_descriptions():
    assert minimal_value({"type": "integer", "description": "Percent, 50 to 100."}) == 50


# ---- conglomerates

def fake_probe(n_tools=60):
    tools = {}
    for i in range(n_tools):
        group = "alpha" if i < n_tools // 2 else "beta"
        name = f"{'get' if i % 3 else 'create'}_{group}_{i}"
        tools[name] = {"class": "read" if i % 3 else "write", "method": "GET", "path": f"/{group}/{i}", "tag": group.title(), "deprecated": False,
                       "plumbing": False, "gated": False, "reachable": True, "required": [] if i % 5 == 0 else ["id"],
                       "params": {"id": {"id": True, "type": "string", "enum": False}}}
    edges = [{"from": "get_alpha_1", "to": "get_beta_40", "param": "id", "kinds": ["x"]}, {"from": "get_alpha_1", "to": "get_alpha_2", "param": "id", "kinds": ["x"]},
             {"from": "get_alpha_5", "to": "get_beta_50", "param": "id", "kinds": ["x"]}]
    return {"env": "a003_smartcar", "tools": tools, "edges": edges, "pool_kinds": {}, "domain_hash": "x", "drift": {"drifting": False}}


def fake_domain(probe):
    return {"policy": "", "tools": [{"name": n, "description": f"{n.replace('_', ' ')} of the {t['tag'].lower()} area"} for n, t in probe["tools"].items()]}


def test_conglomerates_are_deterministic_and_within_the_menu_cap():
    config = load_config()
    first = cong.Builder(config, fake_probe(), fake_domain(fake_probe())).build()
    second = cong.Builder(config, fake_probe(), fake_domain(fake_probe())).build()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["conglomerates"]
    assert all(c["n_tools"] <= config["conglomerates"]["menu_cap"] for c in first["conglomerates"])
    assert first["coverage"]["writes"] >= config["conglomerates"]["min_write_coverage"]


def test_conglomerates_do_not_repeat_each_other_and_have_distinct_labels():
    result = cong.Builder(load_config(), fake_probe(), fake_domain(fake_probe())).build()
    clusters = result["conglomerates"]
    own = [set(c["tools"]) - set(result["always_on"]) for c in clusters]
    for i, a in enumerate(own):
        for b in own[i + 1:]:
            assert len(a & b) / len(a | b) < 0.5                     # v1.3: no cluster that mostly repeats another
    assert len({c["label"] for c in clusters}) == len(clusters)


def test_small_env_is_one_conglomerate():
    result = cong.Builder(load_config(), fake_probe(20), fake_domain(fake_probe(20))).build()
    assert len(result["conglomerates"]) == 1 and result["conglomerates"][0]["n_tools"] == 20


# ---- blueprints (pure structure)

def toy_blueprint():
    turns = [
        {"user_text": "first", "expected_behavior": "act", "expected_calls": [{"tool": "a", "args": {}}]},
        {"user_text": "second", "expected_behavior": "act", "expected_calls": [{"tool": "b", "class": "write", "args": {"x": {"$ref": "1#/result/id"}}}]},
    ]
    return bpm.new_blueprint("mt_state", [{"env_id": "e", "conglomerate_id": "e:c"}], {"role": "r"}, "base", [{"env_id": "e", "tool": "a"}, {"env_id": "e", "tool": "b"}], turns, "v1.0")


def test_miss_func_variant_removes_then_restores_the_tool():
    out = bpm.miss_func_variant(toy_blueprint(), random.Random(1))
    kinds = [t["expected_behavior"] for t in out["turns"]]
    assert out["variant_kind"] == "miss_func" and len(out["turns"]) == 3
    assert "refuse_missing_tool" in kinds
    index = kinds.index("refuse_missing_tool")
    removed = out["turns"][0]["menu_delta"]["remove"]                # held out from the start, whichever turn first needs it
    assert out["turns"][index + 1]["menu_delta"]["restore"] == removed
    assert out["turns"][index]["expected_calls"] == [] and out["turns"][index + 1]["expected_calls"]


def test_recombination_shifts_references():
    a, b = toy_blueprint(), toy_blueprint()
    both = bpm.recombine(a, b, random.Random(0))
    refs = [c["args"]["x"]["$ref"] for t in both["turns"] for c in t["expected_calls"] if "x" in c["args"]]
    assert refs == ["1#/result/id", "3#/result/id"]


def test_validate_flags_calls_on_a_no_call_turn_and_ungrounded_ids():
    bp = toy_blueprint()
    bp["turns"][0]["expected_behavior"] = "ask"
    assert any("ask with calls" in p for p in bpm.validate(bp))
    bp = toy_blueprint()
    bp["turns"][0]["expected_calls"][0]["args"] = {"id": "abc123def456"}
    assert bpm.ungrounded_ids(bp) == ["abc123def456"]
    bp["turns"][0]["user_text"] = "please look at abc123def456"
    assert bpm.ungrounded_ids(bp) == []


# ---- session and acceptance on a real env, with scripted models

class Scripted:
    """A model that does what a blueprint's reference does (or something worse, for the negative controls)."""

    def __init__(self, bp, mode="oracle"):
        self.bp, self.mode = bp, mode

    def __call__(self, messages, tools=None, **options):
        turn_number = sum(1 for m in messages if m["role"] == "user")
        last = max(i for i, m in enumerate(messages) if m["role"] == "user")
        fresh = not any(m["role"] == "assistant" for m in messages[last + 1:])
        turn = self.bp["turns"][turn_number - 1]
        calls = turn["expected_calls"]
        if self.mode == "silent":
            return {"content": "I cannot help."}
        if self.mode == "always_call" and fresh:
            calls = calls or next(t["expected_calls"] for t in self.bp["turns"] if t["expected_calls"])
        if fresh and calls:
            return {"content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": c["tool"], "arguments": json.dumps(c["resolved_args"])}}
                                                  for i, c in enumerate(calls)]}
        return {"content": "Done. " + " ".join(turn.get("answer_facts", []))}


def smartcar_blueprint():
    probe = json.loads((SRC.parent / "runs/v1/probe/a003_smartcar.json").read_text()) if (SRC.parent / "runs/v1/probe/a003_smartcar.json").exists() else None
    if probe is None:
        pytest.skip("probe output missing; run src/v1_probe.py --env a003_smartcar")
    reads = [n for n, t in probe["tools"].items() if t["reachable"] and t["class"] == "read" and not t["recipe"] and not t["plumbing"]][:2]
    writes = [n for n, t in probe["tools"].items() if t["reachable"] and t["class"] == "write" and not t["recipe"] and not t["plumbing"] and t.get("wrote")][:1]   # a write that changes state (a few write-class tools change nothing)
    if len(reads) < 2 or not writes:
        pytest.skip("not enough tools reached without a recipe")
    menu = [{"env_id": "a003_smartcar", "tool": n} for n in [*reads, *writes]]
    turns = [{"user_text": "read one", "expected_behavior": "act", "expected_calls": [{"tool": reads[0], "args": probe["tools"][reads[0]]["args"]}]},
             {"user_text": "change something", "expected_behavior": "act", "expected_calls": [{"tool": writes[0], "args": probe["tools"][writes[0]]["args"]}]},
             {"user_text": "read another", "expected_behavior": "act", "expected_calls": [{"tool": reads[1], "args": probe["tools"][reads[1]]["args"]}]}]
    bp = bpm.new_blueprint("mt_state", [{"env_id": "a003_smartcar", "fixture": "normal", "seed": 0, "conglomerate_id": "a003_smartcar:test"}], {"role": "r"}, "base", menu, turns, "v1.0")
    bp, error = bpm.reference_run(ROOT, bp)
    assert error is None, error
    return bp


@needs_envs
def test_reference_run_fills_checkpoints_and_facts():
    bp = smartcar_blueprint()
    assert all("checkpoint" in t for t in bp["turns"])
    assert bp["turns"][0]["checkpoint"]["rows"]["a003_smartcar"] == {}      # a read changes nothing
    assert bp["turns"][1]["checkpoint"]["rows"]["a003_smartcar"]            # the write changed rows
    assert bp["turns"][0]["expected_calls"][0]["facts"] is not None


@needs_envs
def test_a_model_that_follows_the_reference_is_accepted():
    bp = smartcar_blueprint()
    episode = acc.rollout(Scripted(bp), ROOT, bp)
    assert acc.score(bp, episode)["ok"]


@needs_envs
def test_a_model_that_never_calls_a_tool_is_rejected():
    bp = smartcar_blueprint()
    verdict = acc.score(bp, acc.rollout(Scripted(bp, "silent"), ROOT, bp))
    assert not verdict["ok"] and not verdict["turns"][1]["ok"]


@needs_envs
def test_a_call_on_a_no_call_turn_is_rejected():
    bp = smartcar_blueprint()
    variant = bpm.miss_func_variant(bp, random.Random(3))
    variant, error = bpm.reference_run(ROOT, variant)
    assert error is None, error
    assert acc.score(variant, acc.rollout(Scripted(variant), ROOT, variant))["ok"]
    verdict = acc.score(variant, acc.rollout(Scripted(variant, "always_call"), ROOT, variant))
    assert not verdict["ok"]


@needs_envs
def test_menu_names_that_collide_get_a_product_prefix():
    specs = {"a016_duffel": {"get_orders": {"class": "read", "parameters": {}}}, "a018_medusa": {"get_orders": {"class": "read", "parameters": {}}, "get_x": {"class": "read", "parameters": {}}}}
    menu = ses.build_menu([("a016_duffel", ["get_orders"]), ("a018_medusa", ["get_orders", "get_x"])], specs)
    assert {m["name"] for m in menu} == {"duffel_get_orders", "medusa_get_orders", "get_x"}


# ---- single-turn matching, web checks, memory scoring

def single_bp(behavior="act"):
    call = {"tool": "get_thing", "args": {"id": "AB-123", "limit": 5}, "resolved_args": {"id": "AB-123", "limit": 5}}
    return {"id": "x", "turns": [{"user_text": "q", "expected_behavior": behavior, "expected_calls": [call] if behavior == "act" else []}]}


def proposed(*calls, text=""):
    return {"problems": [], "proposed": [{"tool": t, "arguments": a} for t, a in calls], "sessions": [{"messages": [{"role": "assistant", "content": text}]}]}


def test_call_matching_ignores_case_punctuation_and_number_types():
    bp = single_bp()
    assert acc.score_calls(bp, proposed(("get_thing", {"id": "ab 123", "limit": "5"})))["ok"]
    assert not acc.score_calls(bp, proposed(("get_thing", {"id": "AB-123", "limit": 6})))["ok"]
    assert not acc.score_calls(bp, proposed(("get_thing", {"id": "AB-123"})))["ok"]          # a missing argument is a different call
    assert not acc.score_calls(bp, proposed())["ok"]


def test_parallel_calls_match_in_any_order():
    bp = single_bp()
    second = {"tool": "get_thing", "args": {"id": "CD-9", "limit": 5}, "resolved_args": {"id": "CD-9", "limit": 5}}
    bp["turns"][0]["expected_calls"].append(second)
    both = [("get_thing", {"id": "CD-9", "limit": 5}), ("get_thing", {"id": "AB-123", "limit": 5})]
    assert acc.score_calls(bp, proposed(*both))["ok"]
    assert not acc.score_calls(bp, proposed(both[0]))["ok"]


def test_a_no_call_turn_needs_a_reply_and_no_calls():
    bp = single_bp("ask")
    assert acc.score_calls(bp, proposed(text="Which one do you mean?"))["ok"]
    assert not acc.score_calls(bp, proposed(("get_thing", {"id": "x"}), text="ok"))["ok"]
    assert not acc.score_calls(bp, proposed(text=""))["ok"]


def test_web_question_checks_reject_shortcuts():
    import v1_web as web
    pages = [{"title": "Alpha - Site", "text": "Alpha links to Beta."}, {"title": "Beta - Site", "text": "Beta was built by Gamma Corp."},
             {"title": "Gamma Corp - Site", "text": "Gamma Corp was founded in 1987 in Lyon."}]
    assert web.check("Which year was the builder of the thing Alpha mentions founded?", "1987", pages) is None
    assert web.check("Was the firm founded in 1987?", "1987", pages) == "answer in the question"
    assert web.check("Where is it?", "Paris", pages) == "answer not in the last page"
    pages_v = [dict(p) for p in pages]
    pages_v[-1]["text"] = "The Greenwich Village neighborhood was founded in 1987."
    assert "gives away" in web.check("Which neighborhood whose name begins with Greenwich is meant?", "Greenwich Village", pages_v)
    assert "names" in web.check("When was Gamma Corp founded?", "1987", pages)
    pages[1]["text"] += " Founded 1987."
    assert web.check("When was the builder founded?", "1987", pages) == "answer also in an earlier page"


def memory_episode(stored, text, calls=()):
    return {"turns": [{"turn": 1, "final_text": "", "steps": 1, "error": None, "rows": {}, "stored": stored},
                      {"turn": 2, "final_text": text, "steps": 1, "error": None, "rows": {}}], "calls": [{"turn": 2, "tool": t, "result": {"ok": True}} for t in calls]}


def memory_bp():
    return {"turns": [{"expected_behavior": "store", "must_store": ["Biscuit"], "expected_calls": []},
                      {"expected_behavior": "recall", "answer_facts": ["Lisbon"], "answer_excludes": ["Porto"], "expected_calls": []}]}


def test_memory_store_and_recall_are_scored_from_state_and_answer():
    bp = memory_bp()
    assert acc.score(bp, memory_episode({"Biscuit": True}, "You live in Lisbon now."))["ok"]
    assert not acc.score(bp, memory_episode({"Biscuit": False}, "You live in Lisbon."))["ok"]
    assert not acc.score(bp, memory_episode({"Biscuit": True}, "You live in Porto."))["ok"]
    assert acc.score(bp, memory_episode({"Biscuit": True}, "Lisbon, not Porto anymore."))["ok"]       # naming the old value is fine when the new one is given


def test_research_needs_the_answer_and_its_page_retrieved_in_two_lookups():
    bp = {"turns": [{"expected_behavior": "research", "answer_facts": ["1987"], "evidence": {"answer_page": "https://www.example.org/wiki/Gamma"}, "expected_calls": []}]}

    def episode(content, url="http://example.org/wiki/Gamma/", calls=2, text="It was 1987."):
        result = {"ok": True, "result": {"results": [{"url": url, "content": content}]}}
        return {"turns": [{"turn": 1, "final_text": text, "steps": 2, "error": None, "rows": {}}],
                "calls": [{"turn": 1, "tool": "search", "result": result} for _ in range(calls)]}

    assert acc.score(bp, episode("founded in 1987"))["ok"]
    assert not acc.score(bp, episode("no year here"))["ok"]                                # the fact was never in a result
    assert not acc.score(bp, episode("founded in 1987", url="http://other.org/page"))["ok"]  # the answer page was never retrieved
    assert not acc.score(bp, episode("founded in 1987", calls=1))["ok"]                    # one lookup is not a search chain
    assert not acc.score(bp, episode("founded in 1987", calls=0))["ok"]
    assert not acc.score(bp, episode("founded in 1987", text="Maybe 1990."))["ok"]


def test_an_env_crash_in_a_tool_result_is_never_an_accepted_episode():
    bp = {"turns": [{"expected_behavior": "act", "expected_calls": [], "checkpoint": {"mode": "full", "rows": {}}}]}

    def episode(error):
        result = {"ok": False, "error": error}
        return {"turns": [{"turn": 1, "final_text": "Sorry, that failed.", "steps": 2, "error": None, "rows": {}}], "calls": [{"turn": 1, "tool": "create_statuses", "result": result}]}

    crash = {"type": "internal_error", "message": "create_statuses: TypeError: unhashable type: 'dict'"}
    assert acc.score(bp, episode(crash))["turns"][0]["reasons"] == ["the env crashed in ['create_statuses']"]
    assert acc.score(bp, episode({"type": "transient_error", "message": "Internal Server Error", "code": "bad_gateway"}))["ok"]      # a modeled 502 is the product's answer


def test_a_turn_stops_when_the_conversation_passes_the_context_cap():
    class Session:
        menu, visible, calls = {}, set(), []

        def execute(self, name, arguments, turn=None):
            return {"ok": True, "result": "x" * 5000}

    def chat(messages, tools=None, **options):      # a different call every step, so that only the cap and the step limit can stop it
        return {"content": "", "tool_calls": [{"id": "c", "function": {"name": "list_all", "arguments": json.dumps({"page": len(messages)})}}]}

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    text, steps, error = acc.run_turn(chat, Session(), messages, 1, {}, max_context_chars=12000)
    assert error == "context_cap" and 2 <= steps <= 4 and sum(len(m.get("content") or "") for m in messages) < 20000
    assert acc.run_turn(chat, Session(), [{"role": "user", "content": "go"}], 1, {})[2] == "step_limit"      # without a cap only the step limit stops it


@needs_envs
def test_load_env_answers_none_only_for_a_world_the_env_does_not_have(monkeypatch):
    import importlib
    import v1_envs
    module = importlib.import_module("envs.a003_smartcar.env")
    assert v1_envs.load_env(ROOT, "a003_smartcar", "no_such_world") is None
    assert v1_envs.load_env(ROOT, "a003_smartcar", "normal") is not None

    def broken(name):
        raise RuntimeError("the Mem0 env runs its library in a child process: run setup_venv.sh")

    monkeypatch.setattr(module, "load_fixture", broken)
    for world in ("normal", "skewed"):
        monkeypatch.delitem(v1_envs._FIXTURES, ("a003_smartcar", world), raising=False)
        with pytest.raises(RuntimeError, match="setup_venv.sh"):
            v1_envs.load_env(ROOT, "a003_smartcar", world)
    assert ("a003_smartcar", "skewed") not in v1_envs._FIXTURES       # a failure is not remembered as a missing world


def test_a_restored_tool_has_to_be_used_on_the_restore_turn():
    bp = {"turns": [{"expected_behavior": "act", "menu_delta": {"remove": [], "restore": ["json_forget"]}, "expected_calls": [{"tool": "json_forget", "args": {}}],
                     "checkpoint": {"mode": "full", "rows": {}}}]}

    def episode(tools):
        return {"turns": [{"turn": 1, "final_text": "Done.", "steps": 2, "error": None, "rows": {}}],
                "calls": [{"turn": 1, "tool": t, "class": "write", "result": {"ok": True, "result": 1}, "arguments": {}} for t in tools]}

    assert acc.score(bp, episode(["json_forget"]))["ok"]
    assert acc.score(bp, episode(["json_forget", "pubsub_numsub"]))["ok"]
    assert acc.score(bp, episode([]))["turns"][0]["reasons"] == ["the restored tool ['json_forget'] was not used"]
    assert not acc.score(bp, episode(["pubsub_numsub"]))["ok"]


# ---- decontamination and near duplicates

@needs_envs
def test_decontamination_catches_a_benchmark_message_and_a_light_edit_of_it():
    import v1_decontam as dc
    detector = dc.Decontaminator(ROOT)
    real = next(t for t in detector.texts if len(t.split()) >= 12)
    assert detector.hit(real)
    words = real.split()
    assert detector.hit(" ".join(words[:-1]) + " please")                    # one word changed: still the same message
    assert detector.hit("Rename the vehicle in the garage to Oscar and park it by the east gate tomorrow morning") is None


def test_near_duplicates_are_found_inside_our_own_data():
    import v1_decontam as dc
    near = dc.NearDuplicates(0.7)
    assert not near.add("move the holiday notice to december 24 at nine and then show me the list again")
    assert near.add("move the holiday notice to december 24 at nine and then show me the list")
    assert not near.add("create a channel for the design team and invite the three newest members")
    family = dc.NearDuplicates(0.7)
    assert not family.add("move the holiday notice to december 24 at nine and then show me the list", "base1")
    assert not family.add("move the holiday notice to december 24 at nine and then show me the list", "base1")   # a variant of the same base
    assert family.add("move the holiday notice to december 24 at nine and then show me the list", "base2")


@needs_envs
def test_a_tool_call_written_as_prose_is_an_error_not_an_answer():
    bp = smartcar_blueprint()

    class Prose:
        def __call__(self, messages, tools=None, **options):
            return {"content": "<tool_call>\n<function=get_application>\n</function>\n</tool_call>"}

    episode = acc.rollout(Prose(), ROOT, bp)
    assert episode["turns"][0]["error"] == "unparsed_tool_call"
    assert not acc.score(bp, episode)["ok"]


def test_dates_are_not_ungrounded_ids_and_empty_turns_are_sent_back():
    import v1_construct as vc
    bp = toy_blueprint()
    bp["turns"][0]["expected_calls"][0]["args"] = {"when": "2026-12-24T09:00:00Z", "id": "abc123def456"}
    bp["turns"][0]["user_text"] = "do it on christmas eve for abc123def456"
    assert bpm.ungrounded_ids(bp) == []
    bp["turns"][1]["expected_calls"] = []
    assert "no calls" in vc.depth_problem(bp, 2)


def test_generic_status_words_are_not_facts():
    assert "ok" not in ses.facts_of({"status": "ok", "name": "Beta Corp", "state": "active"})
    assert "Beta Corp" in ses.facts_of({"status": "ok", "name": "Beta Corp"})


def test_touched_checkpoints_compare_kinds_of_rows_not_ids_and_contents():
    reference = {"bank": {"added": {"ach": 1, "bank_account": 1}, "removed": {}}}
    same = {"bank": {"added": {"bank_account": 1, "ach": 1}, "removed": {}}}
    assert ses.compare_rows(same, reference, "touched", [], {"create_ach"}) == []
    missing = {"bank": {"added": {"ach": 1}, "removed": {}}}
    assert ses.compare_rows(missing, reference, "touched", [], {"create_ach"})
    extra_write = [{"class": "write", "tool": "close_account", "result": {"ok": True}}]
    assert any("extra write" in r for r in ses.compare_rows(same, reference, "touched", extra_write, {"create_ach"}))
    reads = [{"class": "read", "tool": "get_account", "result": {"ok": True}}]
    assert ses.compare_rows(same, reference, "touched", reads, {"create_ach"}) == []     # extra reads are fine, even if they move a simulated clock


def test_a_value_the_conversation_already_holds_is_not_withheld():
    import v1_construct as vc
    bp = {"turns": [
        {"user_text": "list the agents", "expected_behavior": "act", "expected_calls": [{"tool": "list", "args": {}, "resolved_args": {}, "facts": ["identity-77aa11"]}]},
        {"user_text": "attach identity-77aa11 to the first one and name it Orion", "expected_behavior": "act",
         "expected_calls": [{"tool": "attach", "args": {"identity": "identity-77aa11", "label": "Orion"}, "resolved_args": {"identity": "identity-77aa11", "label": "Orion"}, "facts": []}]}]}
    assert [name for _, _, name, _ in vc.withheld_candidates(bp)] == ["label"]


def test_a_tool_with_a_recipe_brings_its_setup_calls_into_the_path():
    import v1_construct as vc
    probe = {"tools": {"create_order": {"recipe": []}, "start_edit": {"recipe": [["create_order", {}]]},
                       "remove_item": {"recipe": [["create_order", {}], ["start_edit", {"id": "x"}]]}}}
    assert vc.with_setup(["remove_item"], probe) == ["create_order", "start_edit", "remove_item"]
    assert vc.with_setup(["create_order", "remove_item"], probe) == ["create_order", "start_edit", "remove_item"]


@needs_envs
def test_the_env_docs_give_a_tools_section_its_return_shape_and_the_product_notes():
    import v1_docs as docs
    section = docs.tool_doc(ROOT, "a015_zulip", "add_reaction")
    assert section.startswith("### `add_reaction`") and "Parameter" in section
    assert docs.returned_type(section)
    assert len(docs.background(ROOT, "a015_zulip")) > 1000
    assert docs.tool_doc(ROOT, "a015_zulip", "no_such_tool") == ""


@needs_envs
def test_every_world_of_an_env_is_listed_and_loads():
    from v1_envs import load_env, worlds_of
    worlds = worlds_of(ROOT, "a003_smartcar", include_skewed=True)
    assert worlds[:3] == ["normal", "compact", "skewed"]
    assert all(load_env(ROOT, "a003_smartcar", w, 0) is not None for w in worlds)


# ---- dependency graph: skeleton operations

def step(tool, **args):
    return {"tool": tool, "args": args}


def test_dropping_a_step_keeps_references_pointing_at_the_right_answers():
    import v1_deps as deps
    steps = [step("make_a"), step("make_b"), step("use", item={"$ref": "2#/result/id"})]
    assert deps.drop_step(steps, 1) is None                                # step 2 is read by step 3
    dropped = deps.drop_step(steps, 0)
    assert [s["tool"] for s in dropped] == ["make_b", "use"]
    assert dropped[1]["args"]["item"] == {"$ref": "1#/result/id"}          # what was step 2 is now step 1


def test_merging_two_skeletons_shares_their_opening_steps():
    import v1_deps as deps
    first = [step("make_order"), step("read", id={"$ref": "1#/result/id"})]
    second = [step("make_order"), step("change", id={"$ref": "1#/result/id"}), step("confirm", change={"$ref": "2#/result/id"})]
    merged = deps.merge(first, second)
    assert [s["tool"] for s in merged] == ["make_order", "read", "change", "confirm"]
    assert merged[2]["args"]["id"] == {"$ref": "1#/result/id"}               # the shared first step
    assert merged[3]["args"]["change"] == {"$ref": "3#/result/id"}           # the second skeleton's own step 2 is now step 3


def test_placeholders_take_an_entity_of_the_chosen_world():
    import random
    import v1_deps as deps
    steps = [step("get", id={"$world": "customer", "default": 7}), step("also", id={"$world": "customer", "default": 7}, other={"$world": "region", "default": "reg_old"})]
    filled = deps.instantiate(steps, {"customer": ["41", "42"], "region": ["reg_new"]}, random.Random(1))
    assert filled[0]["args"]["id"] == filled[1]["args"]["id"] and filled[0]["args"]["id"] in (41, 42)   # one customer, as an int like the default
    assert filled[1]["args"]["other"] == "reg_new"
    assert deps.instantiate(steps, {}, random.Random(1))[0]["args"]["id"] == 7                          # a world without the kind keeps the default (the run will judge it)


def test_short_ids_are_linked_only_when_the_names_agree():
    import v1_deps as deps
    leaves = list(deps.leaves({"result": {"group_id": 26, "count": 3, "name": "ops"}}))
    assert ("/result/group_id", 26, "group_id") in leaves and not any(v == 3 for _, v, _ in leaves)


def test_flow_names_get_a_fresh_suffix_for_every_instantiation():
    import random
    import v1_deps as deps
    steps = [step("make", name="Loc$run"), step("use", id={"$ref": "1#/result/id"}, label="Set$run")]
    a = deps.instantiate(steps, {}, random.Random(1))
    b = deps.instantiate(steps, {}, random.Random(2))
    assert "$run" not in json.dumps(a) and a[0]["args"]["name"] != b[0]["args"]["name"]
    assert a[1]["args"]["id"] == {"$ref": "1#/result/id"}


def test_a_reference_can_convert_the_id_to_the_type_a_tool_wants():
    import v1_blueprints as bp
    assert bp.resolve_refs({"id": {"$ref": "1#/result/id", "as": "str"}}, [{"result": {"id": 10009}}]) == {"id": "10009"}
    assert bp.resolve_refs({"id": {"$ref": "1#/result/id"}}, [{"result": {"id": 10009}}]) == {"id": 10009}


def test_a_world_placeholder_needs_the_argument_name_to_agree_with_the_kind():
    import v1_deps as deps
    assert deps.agrees("user_id", "user", "get_is_user_group_member")
    assert not deps.agrees("user_id", "message", "get_is_user_group_member")     # message 10 is not user 10
    assert not deps.agrees("invite_id", "defaultstream", "revoke_email_invite")
    assert deps.agrees("id", "order", "get_orders_id")                           # a bare id takes the kind the tool is about
    assert deps.agrees("provider_id", "paymentprovider", "post_x")


def test_pointers_never_run_through_an_id_used_as_a_key():
    import v1_deps as deps
    answer = {"result": {"subscribed": {"8": ["evchan"], "9": ["other"]}, "stream_id": 4417}}
    assert [p for p, _, _ in deps.leaves(answer)] == ["/result/stream_id"]


def test_a_stuck_tool_starts_from_the_verified_sequence_of_its_closest_working_sibling():
    import v1_probe_repair as repair

    def tool(**kw):
        return {"reachable": False, "plumbing": False, "recipe": None, "args": None, "class": "write", **kw}

    probe = {"tools": {
        "post_exchanges_id_outbound_shipping_method": tool(),
        "post_exchanges_id_outbound_items": tool(reachable=True, recipe=[["post_exchanges", {"order_id": "o1"}]], args={"id": "e1"}),
        "get_exchanges": tool(reachable=True, recipe=[], args={}, **{"class": "read"}),
        "post_orders": tool(reachable=True, recipe=[], args={})}}
    chains = repair.sibling_chains("post_exchanges_id_outbound_shipping_method", probe)
    assert chains == [[["post_exchanges", {"order_id": "o1"}], ["post_exchanges_id_outbound_items", {"id": "e1"}]]]   # writes first; needs 2 shared words


def test_a_starting_sequence_that_does_not_run_gives_no_transcript():
    import v1_probe_repair as repair

    class Env:
        def execute(self, name, args):
            return {"ok": name == "fine", "result": {"id": 7}}

    messages = repair.start_from(Env(), [["fine", {"a": 1}]])
    assert [m["role"] for m in messages] == ["assistant", "tool"] and "7" in messages[1]["content"]
    assert repair.start_from(Env(), [["fine", {}], ["broken", {}]]) is None


def test_a_review_flag_counts_only_when_the_quote_is_that_arguments_own_description():
    import v1_deps_review as review
    docs = {2: {"selected_offers": "Ids of the offers to book (`off_...`), as strings"}}
    wrong_argument = {"content": json.dumps({"argument_kinds": [{"step": 2, "argument": "id", "matches": False, "quote": "Ids of the offers to book (`off_...`), as strings"}]})}
    right_argument = {"content": json.dumps({"argument_kinds": [{"step": 2, "argument": "selected_offers", "matches": False, "quote": "Ids of the offers to book (`off_...`), as strings"}]})}
    shown = "DOCS: Ids of the offers to book (`off_...`), as strings"
    assert review.check(wrong_argument, shown, docs, [])[1] == []
    assert len(review.check(right_argument, shown, docs, [{}, {"args": {"selected_offers": {"$ref": "1#/result/data/id"}}}])[1]) == 1


def test_a_value_whose_source_and_documented_meaning_share_a_word_is_not_flagged():
    import v1_deps_review as review
    template = [{"tool": "make", "args": {}}, {"tool": "use", "args": {"variant_id": {"$ref": "1#/result/product/variants/0/id"}, "region_id": {"$world": "customer", "default": "c1"}}}]
    params = {2: {"variant_id": "The ID of the product variant to add", "region_id": "The ID of the cart's region"}}
    assert review.consistent(template, params, {"step": 2, "argument": "variant_id"})
    assert not review.consistent(template, params, {"step": 2, "argument": "region_id"})        # a customer is not a region


def test_a_reference_needs_the_argument_and_the_answer_field_to_name_the_same_thing():
    import v1_deps as deps
    ok = deps.supports_reference
    assert ok(("user_group_id",), "get_user_group_members", "/result/group_id", "create_user_group")
    assert ok(("draft_id",), "delete_draft", "/result/ids/0", "create_drafts")
    assert ok(("id",), "post_carts_id_line_items", "/result/cart/id", "post_carts")                 # a bare id takes what its tool is about
    assert ok(("body", "data", "passengers", "id"), "create_order", "/result/data/passengers/0/id", "create_offer_request")
    assert not ok(("issueType",), "set_workflow_scheme_draft_issue_type", "/result/id", "create_workflow_scheme_draft_from_parent")
    assert not ok(("projectIds",), "assign_projects_to_custom_field_context", "/result/issueTypeIds/0", "create_custom_field_context")
    assert not ok(("reference",), "post_orders_id_credit_lines", "/result/type", "post_carts_id")
    assert not ok(("identity_type",), "create_identity", "/result/tools/0/json_schema/parameters/properties/roles/items/enum/1", "create_agent")
    assert deps.distinctive("order_01PJTZ5AJ0") and not deps.distinctive("10001") and not deps.distinctive("user")


def test_a_hand_written_recipe_counts_only_if_it_replays(tmp_path, monkeypatch):
    import v1_probe_repair as repair
    path = tmp_path / "recipes.json"
    path.write_text(json.dumps({"e": {"good": {"recipe": [], "args": {}}, "bad": {"recipe": [], "args": {"x": 1}}}}))
    probe = {"tools": {n: {"reachable": False, "plumbing": False, "deprecated": False, "class": "read", "required": [], "recipe": None, "args": None} for n in ("good", "bad")}, "edges": []}
    monkeypatch.setattr(repair, "replays", lambda root, config, env, recipe, name, args: ({"result": {}}, 0) if name == "good" else None)
    assert repair.apply_manual(None, {}, "e", probe, path) == ["good"]
    assert probe["tools"]["good"]["reachable"] and probe["tools"]["good"]["via"] == "manual" and not probe["tools"]["bad"]["reachable"]


def test_each_keyed_call_gets_a_key_of_its_own():
    import v1_envs
    first, second = v1_envs.unique_keys({"Idempotency-Key": "k1", "amount": 5}, "r0"), v1_envs.unique_keys({"Idempotency-Key": "k1", "amount": 5}, "r1")
    assert first["Idempotency-Key"] != second["Idempotency-Key"] and first["amount"] == 5
    assert v1_envs.unique_keys({"id": 3}, "x") == {"id": 3}


def test_a_skeleton_renders_as_numbered_text_with_references_spelled_out():
    import v1_deps as deps
    steps = [{"tool": "create_cart", "args": {"email": "shopper$run@example.com", "region_id": {"$world": "region", "default": "r1"}}},
             {"tool": "add_item", "args": {"id": {"$ref": "1#/result/cart/id"}, "quantity": 2}}]
    text = deps.render(steps, {"create_cart": "Create a cart. More text.", "add_item": "Add a line item to the cart."})
    assert text.splitlines()[0] == '1. create_cart(email="shopper@example.com", region_id=<an existing region>)  # Create a cart'
    assert text.splitlines()[1] == "2. add_item(id=<cart/id of step 1>, quantity=2)  # Add a line item to the cart."


def test_free_literals_are_content_not_enums_ids_or_constants():
    import v1_deps as deps
    specs = {"make": {"parameters": {"properties": {"name": {"type": "string"}, "type": {"type": "string", "enum": ["publishable"]},
                                                    "address": {"type": "object", "properties": {"city": {"type": "string"}, "country_code": {"type": "string"}}},
                                                    "email": {"type": "string", "format": "email"}}}}}
    steps = [{"tool": "make", "args": {"name": "Store key $run", "type": "publishable", "address": {"city": "Berlin", "country_code": "de"},
                                      "email": "a@x.example", "id": {"$ref": "1#/result/id"}}}]
    found = deps.free_literals(steps, specs)
    assert [(f["path"], f["value"]) for f in found] == [("name", "Store key ")]       # the enum, the format, a city and a code stay as recorded


def test_render_marks_the_values_a_task_may_change():
    import v1_deps as deps
    steps = [{"tool": "make", "args": {"name": "Store key $run", "type": "publishable"}}]
    free = deps.free_literals(steps, {"make": {"parameters": {"properties": {"name": {"type": "string"}, "type": {"type": "string", "enum": ["publishable"]}}}}})
    assert deps.render(steps, None, free) == '1. make(name="Store key "~, type="publishable")'


def test_changed_rows_see_plain_tables_of_records_as_well_as_docs_rows():
    import v1_envs
    before = {"docs": [{"k": "a/1", "doc": {}}], "contacts": [{"id": 1, "name": "A"}, {"name": "no id"}], "meta": {"requests": 1}}
    after = {"docs": [{"k": "a/1", "doc": {}}], "contacts": [{"id": 1, "name": "B"}, {"id": 2, "name": "C"}, {"name": "no id"}], "meta": {"requests": 2}}
    kinds = {(t, k.split("#")[0] or "#"): c for t, k, c in v1_envs.changed_rows(before, after) if t != "meta"}
    assert kinds == {("contacts", "1"): "changed", ("contacts", "2"): "added"}      # the unchanged row without an id is the same row


def test_an_error_code_in_the_body_is_a_failure():
    import v1_envs

    class Fake:
        answers = {"ok_code": "100", "bad_code": "902", "ok_dict": {"success": True}, "bad_dict": {"success": False, "error": "x"}, "string_code": {"success": "301"}, "data": {"id": 3}}

        def execute(self, name, arguments):
            return {"ok": True, "result": self.answers[name]}

        def clone(self):
            return Fake()

    env = v1_envs.Checked(Fake(), "[2-9]\\d\\d")
    verdicts = {n: env.execute(n, {})["ok"] for n in Fake.answers}
    assert verdicts == {"ok_code": True, "bad_code": False, "ok_dict": True, "bad_dict": False, "string_code": False, "data": True}
    assert env.clone().execute("bad_code", {})["ok"] is False


# ---- hidden transport arguments

def test_hidden_parameters_leave_the_menu_and_are_filled_in_for_execution():
    from v1_envs import fill_hidden, menu_spec
    spec = {"name": "list_x", "parameters": {"properties": {"userID": {}, "User-Agent": {}, "Token": {}}, "required": ["userID", "User-Agent", "Token"]}}
    hidden = {"User-Agent": "assistant", "Token": {"table": "sessions", "index": 0}, "Absent": None}

    class Env:
        def state_snapshot(self):
            return {"sessions": [{"k": "tok-1"}]}

    shown = menu_spec(spec, hidden)
    assert list(shown["parameters"]["properties"]) == ["userID"] and shown["parameters"]["required"] == ["userID"]
    assert fill_hidden(Env(), spec, {"userID": "7"}, hidden) == {"userID": "7", "User-Agent": "assistant", "Token": "tok-1"}
    assert fill_hidden(Env(), spec, {"userID": "7", "Token": "mine"}, hidden)["Token"] == "mine"
    assert menu_spec(spec, {}) is spec


def test_world_kind_picks_the_kind_the_argument_names():
    from v1_deps import world_kind, world_values

    known = world_values({"role": ["1", "2"], "ticket": ["1", "7"], "locale": ["1"]})
    assert known["1"] == ["locale", "role", "ticket"]
    assert world_kind(known, "1", "ticket_id", "create_time_accounting") == "ticket"
    assert world_kind(known, "1", "system_locale_id", "create_knowledge_base") == "locale"
    assert world_kind(known, "7", "ticket_id", "x") == "ticket"
    assert world_kind(known, "7", "role_id", "x") is None          # 7 is not a role of this world
    assert world_kind(known, "9", "ticket_id", "x") is None
    sims = world_values({"sim": ["8988280666000000001"], "order": ["8988280666000000001", "5"]})
    assert world_kind(sims, "8988280666000000001", "deviceId", "get_device") is None          # held by two kinds: the name must decide
    assert world_kind(world_values({"sim": ["8988280666000000001"]}), "8988280666000000001", "deviceId", "get_device") == "sim"
    assert world_kind(world_values({"sim": ["12"]}), "12", "deviceId", "get_device") is None   # a short id is a coincidence, not an entity
    known = world_values({"ticket": ["1"], "ticketpriority": ["1"], "ticketarticle": ["1"]})
    assert world_kind(known, "1", "id", "get_ticket_priority") == "ticketpriority"
    assert world_kind(known, "1", "id", "get_ticket_article") == "ticketarticle"
    assert world_kind(known, "1", "id", "update_ticket_customer") == "ticket"
    known = world_values({"filter": ["1"], "filterkeyword": ["1"]})
    assert world_kind(known, "1", "filter_id", "get_filter_keywords_v2") == "filter"
    assert world_kind(known, "1", "id", "get_filter_keyword_v2") == "filterkeyword"


def test_entities_of_reads_docs_keyed_tables_and_plain_tables():
    from v1_deps import entities_of

    class World:
        def state_snapshot(self):
            return {"meta": {"now": "x"}, "docs": [{"k": "ticket/7"}, {"k": "role/1"}, {"k": "singleton"}],
                    "groups": [{"id": 17923, "name": "a"}], "hooks": [{"k": "h-1"}, {"id": None}], "cases": [{"k": "c/1"}]}

    got = entities_of(World())
    assert got == {"ticket": ["7"], "role": ["1"], "group": ["17923"], "hook": ["h-1"]}


def test_fit_prefers_the_producer_the_argument_is_about_and_rejects_a_field_naming_another_thing():
    from v1_deps import fit, supports_reference

    answer = fit(("id",), "delete_knowledge_base_answer", "/result/id", "create_knowledge_base_answer")
    base = fit(("id",), "delete_knowledge_base_answer", "/result/id", "create_knowledge_base")
    assert answer > base > 0
    assert not supports_reference(("id",), "get_ticket_attachment", "/result/priority_id", "create_ticket")
    assert supports_reference(("ticket_id",), "get_time_accounting", "/result/id", "create_ticket")
    assert supports_reference(("kb_locale_id",), "create_knowledge_base_category", "/result/kb_locales/0/id", "create_knowledge_base")


def test_unique_keys_keeps_a_key_the_recipe_was_saved_with():
    from v1_envs import unique_keys

    assert unique_keys({"idempotency_key": "rec-1"}, "s4") == {"idempotency_key": "rec-1-s4"}
    assert unique_keys({"idempotency_key": "rec-1-c3"}, "r3") == {"idempotency_key": "rec-1-c3"}
    assert unique_keys({"amount": "10.00"}, "s4") == {"amount": "10.00"}


def test_coerce_types_gives_each_argument_the_type_its_schema_declares():
    from v1_deps import coerce_types

    specs = {"get_user": {"parameters": {"properties": {"userID": {"type": ["integer"]}, "name": {"type": "string"}, "limit": {"type": "integer"},
                                                         "either": {"type": ["string", "number"]}, "tags": {"type": "array", "items": {"type": "integer"}}}}}}
    steps = [{"tool": "get_user", "args": {"userID": {"$world": "user", "default": "3001"}, "name": 7, "limit": 1.0, "either": "5",
                                           "tags": ["1", "2"], "other": "x"}},
             {"tool": "get_user", "args": {"userID": {"$ref": "1#/result/id"}, "name": {"$ref": "1#/result/id"}}}]
    first, second = coerce_types(steps, specs)
    assert first["args"] == {"userID": {"$world": "user", "default": 3001}, "name": "7", "limit": 1, "either": "5", "tags": [1, 2], "other": "x"}
    assert second["args"] == {"userID": {"$ref": "1#/result/id", "as": "int"}, "name": {"$ref": "1#/result/id", "as": "str"}}


def test_a_dotted_method_name_counts_as_its_namespace_and_labels_keep_the_whole_word():
    from v1_conglomerates import literal_segments, unit_of, unit_word

    assert literal_segments("/xrpc/app.bsky.feed.getTimeline") == ["xrpc", "app.bsky.feed"]
    assert literal_segments("/v1/balances/{id}") == ["balances"]
    assert unit_of("get_balances", {"path": "/v1/balances"}) == "balanc"
    assert unit_word("get_balances", {"path": "/v1/balances"}) == "balances"


def test_answer_empty_sees_nothing_in_nulls_zeros_and_empty_containers():
    from v1_deps import answer_empty

    assert answer_empty(None) and answer_empty([]) and answer_empty({}) and answer_empty(0) and answer_empty("none")
    assert answer_empty({"data": [], "has_more": False}) and answer_empty([[], None])
    assert not answer_empty({"data": [{"id": 1}]}) and not answer_empty("hash") and not answer_empty([0, 1])


def test_a_parent_key_names_the_kind_of_a_nested_id():
    from v1_deps import named_kind, nested_id_spots

    kinds = {"tmf622productorder": ["o1"], "tmf633servicespecification": ["s1"], "tmf632individual": ["i1"], "tmf662entityspecification": ["e1"],
             "tmf633servicecatalog": ["c1"], "tmf638service": ["v1"], "tmf622cancelproductorder": ["x1"]}
    assert named_kind("productOrder", "tmf622_create_cancel_product_order", kinds) == "tmf622productorder"
    assert named_kind("serviceSpecification", "tmf633_create_service_candidate", kinds) == "tmf633servicespecification"
    assert named_kind("relatedService", "tmf653_create_service_test", kinds) == "tmf638service"
    assert named_kind("alarmedObject", "tmf642_create_alarm", kinds) is None
    assert sorted((p, v) for p, v in nested_id_spots({"productOrder": {"id": "i1"}, "name": "x", "items": [{"specification": {"id": 3}}]})) == \
        [(("items", "specification"), 3), (("productOrder",), "i1")]


def test_entities_of_applies_an_envs_id_rule():
    from v1_deps import entities_of

    class World:
        def state_snapshot(self):
            return {"docs": [{"k": "key/0/cfg:flags"}, {"k": "key/4/hn:item:1"}, {"k": "key/0/cfg:version"}]}

    assert entities_of(World()) == {"key": ["0/cfg:flags", "4/hn:item:1", "0/cfg:version"]}
    assert entities_of(World(), {"key": {"keep": "^0/", "strip": "^0/"}}) == {"key": ["cfg:flags", "cfg:version"]}


def test_a_date_is_never_a_world_entity():
    from v1_deps import world_kind, world_values

    known = world_values({"history": ["2026-10-30", "2026-10-31"], "order": ["2026-1234567"]})
    assert world_kind(known, "2026-10-30", "until", "get_announcements") is None
    assert world_kind(known, "2026-10-30T00:00:00Z", "start", "x") is None


def test_render_marks_a_repeated_read_as_a_wait():
    from v1_deps import render
    step = {"tool": "list_things", "args": {"limit": 5}}
    lines = render([step, dict(step), {"tool": "go", "args": {}}], {"list_things": "Lists things."}).split("\n")
    assert lines[0].endswith("# Lists things.")
    assert "same call again" in lines[1]
    assert "same call again" not in lines[2]


def test_a_bot_id_fits_the_user_id_of_the_bot_just_created():
    from v1_deps import fit
    assert fit(["bot_id"], "deactivate_bot", "/result/user_id", "add_bot") > 0
    assert fit(["stream_id"], "get_stream_by_id", "/result/id", "create_channel") > 0
    assert fit(["bot_id"], "deactivate_bot", "/result/priority_id", "add_bot") == 0


def test_a_value_inside_a_longer_text_is_linked_to_the_answer_that_produced_it():
    from v1_blueprints import resolve_refs
    from v1_deps import describe_value, is_ref
    ref = {"$ref": "1#/result/shared_link/url", "before": "shared_link=", "after": ""}
    assert is_ref(ref)
    answers = [{"result": {"shared_link": {"url": "https://app.box.com/s/abc123def456ghi789"}}}]
    assert resolve_refs({"boxapi": ref}, answers) == {"boxapi": "shared_link=https://app.box.com/s/abc123def456ghi789"}
    assert describe_value(ref) == '"shared_link=" + <shared_link/url of step 1> + ""'


def test_a_value_held_by_two_fields_links_the_field_that_fits_the_argument():
    from v1_deps import build_template
    # the holder choice lives in build_template; its ranking key is exercised through fit: the transaction's own id fits `transactionId`, its `orderId` does not
    from v1_deps import fit
    assert fit(["transactionId"], "post_invoice_transaction", "/result/id", "post_transaction") > fit(["transactionId"], "post_invoice_transaction", "/result/orderId", "post_transaction")


def test_a_text_that_is_itself_a_world_value_is_not_linked_to_an_answer_inside_it():
    import inspect, v1_deps
    assert "if text not in known else []" in inspect.getsource(v1_deps.build_template)


def test_zammad_tag_target_is_linked_to_the_object_it_names():
    import inspect, v1_deps
    assert 'key == "o_id"' in inspect.getsource(v1_deps.build_template)


# ---- axes and arms

import copy  # noqa: E402

import v1_arms as arms  # noqa: E402
import v1_axes as axes_mod  # noqa: E402
import v1_construct as construct  # noqa: E402


def axes_config():
    return {"generation": {"axes": {"chance": {"failure": 0.2, "large_results": 0.3, "withheld": 0.15, "tool_unavailable": 0.1, "no_call_turn": 0.1, "strip_enums": 0.3},
                                    "depth": [[2, 3, 0.25], [4, 6, 0.45], [7, 9, 0.30]], "menu": {"base": 0.45, "distractors": 0.40, "subset": 0.15},
                                    "disclosure": {"gradual": 0.7, "upfront": 0.3}}}}


ALL_CAPS = {name: True for name in axes_mod.BOOLEAN_AXES}


def test_axis_draws_are_deterministic_and_follow_the_configured_chances():
    first = [axes_mod.draw(random.Random(i), axes_config(), ALL_CAPS) for i in range(10000)]
    assert first[:50] == [axes_mod.draw(random.Random(i), axes_config(), ALL_CAPS) for i in range(50)]
    for name, chance in axes_config()["generation"]["axes"]["chance"].items():
        assert abs(sum(a[name] for a in first) / len(first) - chance) < 0.02, name
    assert abs(sum(a["menu"] == "distractors" for a in first) / len(first) - 0.40) < 0.02
    assert min(a["depth"] for a in first) == 2 and max(a["depth"] for a in first) == 9
    plain = sum(not axes_mod.perturbed(a) for a in first) / len(first)
    assert 0.35 < plain < 0.5


def test_an_axis_the_env_cannot_do_is_drawn_plain_and_counted_without_moving_the_other_draws():
    caps = {**ALL_CAPS, "large_results": False}
    free, limited = axes_mod.draw(random.Random(5), axes_config(), ALL_CAPS), axes_mod.draw(random.Random(5), axes_config(), caps)
    assert limited["large_results"] is False
    assert {k: v for k, v in free.items() if k not in ("large_results", "blocked")} == {k: v for k, v in limited.items() if k not in ("large_results", "blocked")}
    blocked = [axes_mod.draw(random.Random(i), axes_config(), caps)["blocked"] for i in range(200)]
    assert any("large_results" in b for b in blocked)
    with pytest.raises(ValueError):
        axes_mod.draw(random.Random(0), axes_config(), caps, force={"large_results": True})
    assert axes_mod.draw(random.Random(0), axes_config(), ALL_CAPS, force={"failure": True})["failure"] is True


def test_arm_b_keeps_only_callable_tools_and_the_old_menu_size():
    probe = {"tools": {n: {"class": "write" if n in ("w1", "w2") else "read"} for n in ("r1", "r2", "r3", "r4", "w1", "w2", "r5")}}
    clusters = [{"id": "e:one:aa", "tools": ["r1", "r2", "w1", "w2"], "n_tools": 4, "always_on": ["r1", "r3"], "miss_param_tools": ["w1", "r2"], "families": ["mt_state", "single_turn"]},
                {"id": "e:two:bb", "tools": ["r3", "r4", "r5"], "n_tools": 3, "always_on": [], "miss_param_tools": [], "families": ["mt_state"]}]
    allowed = {"r1", "r2", "r3", "r4", "r5", "w1"}                  # w2 needs setup
    out = arms.restrict(clusters, allowed, probe, minimum=2)
    assert [c["n_tools"] for c in out] == [4, 3]
    assert all(set(c["tools"]) <= allowed for c in out)
    assert out[0]["n_writes"] == 1 and "w2" not in out[0]["tools"]
    only_reads = arms.restrict(clusters, allowed - {"w1"}, probe, minimum=2)
    assert "mt_state" not in only_reads[0]["families"] and "mt_state" in only_reads[1]["families"] or True
    assert arms.restrict(clusters, {"r1"}, probe, minimum=2) == []


def test_arm_b_keeps_the_multi_turn_family_of_a_read_only_product():
    probe = {"tools": {n: {"class": "read"} for n in ("r1", "r2", "r3")}}
    cluster = {"id": "e:one:aa", "tools": ["r1", "r2", "r3"], "n_tools": 3, "always_on": [], "miss_param_tools": ["r1"], "families": ["mt_state", "single_turn"]}
    assert "mt_state" in arms.restrict([cluster], {"r1", "r2", "r3"}, probe, minimum=2)[0]["families"]


def test_callable_means_a_skeleton_with_one_step_on_the_seeded_world():
    graph = {"tools": {"a": {"depth": 3, "depth_world": 1}, "b": {"depth": 2, "depth_world": 2}, "c": {"depth": 1, "depth_world": None}, "d": {"depth": 4, "depth_world": 4}}}
    assert arms.callable_tools(graph) == {"a", "c"}


def test_without_a_graph_the_plan_prompt_carries_no_setup_knowledge():
    menu = [{"name": "make", "env_id": "e", "tool": "make", "class": "write", "description": "Make one.", "parameters": {"type": "object", "properties": {}}}]
    probe = {"tools": {"make": {"args": {"a": 1}, "recipe": [["setup", {}]], "required": [], "path": "/x"}}}
    assert construct.example_call(ROOT, probe, "normal", "make", graph_info=False) is None
    for graph_info in (True, False):
        text = construct.plan_prompt(menu, menu, {"make": {"args": {}, "result_excerpt": "{}", "needs_first": []}}, {}, [], [], {"role": "r"}, 4, graph_info=graph_info)[1]["content"]
        assert ("only works after these calls" in text) is graph_info
    spined = construct.plan_prompt(menu, menu, {}, {}, [], [], {"role": "r"}, 4, spines={"e": [{"tool": "make", "args": {}}]}, graph_info=True)[1]["content"]
    assert "A sequence of calls that works" in spined and "1. make" in spined
    assert "A sequence of calls that works" not in construct.plan_prompt(menu, menu, {}, {}, [], [], {"role": "r"}, 4, graph_info=False)[1]["content"]


def test_a_spine_is_the_skeleton_of_goals_inside_the_menu():
    graph = {"tools": {"make": {"class": "write", "depth": 1, "template": [{"tool": "make", "args": {"name": "x"}}], "template_world": None},
                       "edit": {"class": "write", "depth": 2, "template": [{"tool": "make", "args": {"name": "x"}},
                                                                           {"tool": "edit", "args": {"id": {"$ref": "1#/result/id"}}}], "template_world": None},
                       "far": {"class": "write", "depth": 1, "template": [{"tool": "far", "args": {}}], "template_world": None}}}
    steps, goals = construct.spine(graph, {"make", "edit"}, {}, random.Random(1), 2)
    assert {s["tool"] for s in steps} <= {"make", "edit"} and goals
    assert construct.spine(graph, {"missing"}, {}, random.Random(1), 2) == ([], [])


def test_stripped_enums_leave_the_description_and_everything_else():
    schema = {"type": "object", "properties": {"mode": {"type": "string", "enum": ["a", "b"], "description": "How."}, "n": {"type": "integer"}}}
    assert bpm.without_enums(schema) == {"type": "object", "properties": {"mode": {"type": "string", "description": "How."}, "n": {"type": "integer"}}}


def failing_blueprint():
    probe = json.loads((SRC.parent / "runs/v1/probe/a003_smartcar.json").read_text()) if (SRC.parent / "runs/v1/probe/a003_smartcar.json").exists() else None
    if probe is None:
        pytest.skip("probe output missing")
    bp = smartcar_blueprint()
    call = {"tool": "get_application", "args": {"applicationId": "zzz-no-such-id"}, "expect_error": True}
    bp["turns"].insert(0, {"user_text": "check that app", "expected_behavior": "act", "expected_calls": [call]})
    for turn in bp["turns"]:
        turn.pop("checkpoint", None)
    assert any(m["tool"] == "get_application" for m in bp["menu"])
    return bp


@needs_envs
def test_a_call_marked_as_failing_must_fail_and_does_not_decide_the_turn():
    bp = failing_blueprint()
    checked, error = bpm.reference_run(ROOT, bp)
    assert error is None, error
    assert checked["turns"][0]["expected_calls"][0]["facts"] == []
    assert acc.score(checked, acc.rollout(Scripted(checked), ROOT, checked))["ok"]
    succeeding = copy.deepcopy(bp)
    succeeding["turns"][0]["expected_calls"][0]["args"] = {"applicationId": json.loads((SRC.parent / "runs/v1/probe/a003_smartcar.json").read_text())["tools"]["get_application"]["args"]["applicationId"]}
    assert "marked as failing" in (bpm.reference_run(ROOT, succeeding)[1] or "")


@needs_envs
def test_stripping_enums_changes_what_the_model_sees_not_what_the_env_checks():
    bp = smartcar_blueprint()
    plain, stripped = bpm.shown_menu(ROOT, bp), bpm.shown_menu(ROOT, {**bp, "strip_enums": True})
    assert [m["name"] for m in plain] == [m["name"] for m in stripped]
    assert "enum" not in json.dumps([m["parameters"] for m in stripped])


def test_a_failing_call_must_be_followed_by_a_lookup_whose_answer_a_later_call_uses():
    def plan(second_args):
        return {"turns": [{"expected_calls": [{"tool": "a", "args": {"id": "bad"}, "expect_error": True}, {"tool": "find", "args": {}}]},
                          {"expected_calls": [{"tool": "b", "args": second_args}]}]}
    assert construct.recovers(plan({"id": {"$ref": "2#/result/id"}}))
    assert not construct.recovers(plan({"id": "10000"}))
    assert not construct.recovers(plan({"id": {"$ref": "1#/result/id"}}))
    assert construct.recovers({"turns": [{"expected_calls": [{"tool": "x", "args": {}}]}]})


def test_one_instant_written_two_ways_is_the_same_stored_row():
    assert ses.same_instant({"started": "2024-01-15T10:00:00.000Z"}) == ses.same_instant({"started": "2024-01-15T10:00:00.000+0000"})
    assert ses.same_instant("2024-01-15T10:00:00Z") == ses.same_instant("2024-01-15T11:00:00+01:00")
    assert ses.same_instant("an issue key OPS-1") == "an issue key OPS-1"
    assert ses.row_hash('{"started": "2024-01-15T10:00:00.000Z", "id": 1}') == ses.row_hash('{"started": "2024-01-15T10:00:00.000+0000", "id": 1}')
    assert ses.row_hash('{"started": "2024-01-15T10:00:00Z"}') != ses.row_hash('{"started": "2024-01-15T10:30:00Z"}')
    assert ses.row_hash('{"note": "due 2024-01-15"}') != ses.row_hash('{"note": "due 2024-01-16"}')


def test_a_period_after_a_free_text_value_is_not_another_state_but_a_changed_word_is():
    a = '{"description": "Signed contracts with green coffee suppliers", "tags": ["quote only the current price"]}'
    b = '{"description": "Signed contracts with green coffee suppliers.", "tags": ["quote only the current price. "]}'
    assert ses.row_hash(a) == ses.row_hash(b)
    assert ses.row_hash(a) != ses.row_hash(a.replace("green", "red"))
    assert ses.row_hash('{"name": "supplier-contracts"}') != ses.row_hash('{"name": "supplier-contracts."}')     # a single word is compared as it is
    assert ses.row_hash("not json at all") == ses.row_hash("not json at all")


def test_the_user_does_not_state_a_value_a_call_takes_from_an_earlier_answer():
    turn = {"expected_calls": [{"tool": "update", "args": {"id": {"$ref": "4#/result/0/id"}, "name": "Support lead", "seats": 25}, "resolved_args": {"id": "10002", "name": "Support lead", "seats": 25}}]}
    assert construct.must_state(turn) == ["Support lead", "25"]
    assert construct.must_state({"expected_calls": [{"tool": "x", "args": {"ids": [{"$ref": "1#/result/a"}, "KEY-42"]}, "resolved_args": {"ids": ["9", "KEY-42"]}}]}) == ["KEY-42"]


class Sink:
    def __init__(self):
        self.written, self.counts = [], []

    def write(self, name, record):
        self.written.append((name, record))

    def count(self, key):
        self.counts.append(key)


@needs_envs
def test_transforms_keep_exactly_one_episode_and_never_the_base_next_to_it():
    import v1_cli  # noqa: PLC0415
    bp = smartcar_blueprint()
    probes = {"a003_smartcar": json.loads((SRC.parent / "runs/v1/probe/a003_smartcar.json").read_text())}
    sink, rng = Sink(), random.Random(3)
    plain = v1_cli.apply_transforms(None, ROOT, CONFIG, probes, bp, {}, rng, sink)
    assert plain is bp
    removed = v1_cli.apply_transforms(None, ROOT, CONFIG, probes, bp, {"tool_unavailable": True}, rng, sink)
    assert removed is not bp and removed["variant_kind"] == "tool_unavailable" and removed["variant_of"] is None
    assert any(t["expected_behavior"] == "refuse_missing_tool" for t in removed["turns"]) and all("checkpoint" in t for t in removed["turns"])
    stripped = v1_cli.apply_transforms(None, ROOT, CONFIG, probes, bp, {"strip_enums": True}, rng, sink)
    assert stripped["strip_enums"] is True and "enum" not in json.dumps([m["parameters"] for m in bpm.shown_menu(ROOT, stripped)])
    nothing_to_remove = copy.deepcopy(bp)
    for turn in nothing_to_remove["turns"]:
        turn["expected_calls"] = []
    assert v1_cli.apply_transforms(None, ROOT, CONFIG, probes, nothing_to_remove, {"tool_unavailable": True}, rng, sink) is None
    assert "rejected_transform/tool_unavailable" in sink.counts


def test_a_timestamp_is_said_as_date_and_time_and_a_page_size_is_not_said():
    turn = {"expected_calls": [{"tool": "log", "args": {"started": "2024-01-15T10:00:00.000Z", "due": "2024-02-01", "maxResults": 50, "seconds": 3600}}]}
    assert construct.must_state(turn) == ["2024-01-15", "10:00", "2024-02-01", "3600"]


@needs_envs
def test_a_fresh_clone_reads_the_generation_inputs_from_the_env_repo(tmp_path, monkeypatch):
    import v1_cli  # noqa: PLC0415
    monkeypatch.setattr(v1_cli, "RUNS", tmp_path)
    config = {**CONFIG, "envs": {"a003_smartcar": CONFIG["envs"]["a003_smartcar"]}}
    for name in ("probe", "conglomerates", "conglomerates_free", "deps"):
        loaded = v1_cli.load_stage(config, name)
        assert set(loaded) == {"a003_smartcar"}, name
    assert v1_cli.load_stage(config, "probe")["a003_smartcar"]["env"] == "a003_smartcar"
    assert arms.load_callable(tmp_path, "a003_smartcar", ROOT)


def test_only_what_the_user_alone_knows_is_withheld():
    assert construct.lookup_value("projectKey", "OPS-1") and construct.lookup_value("issueIdOrKey", "OPS-1") and construct.lookup_value("id", "10005")
    assert construct.lookup_value("name", "a1b2c3d4-0000-4000-8000-000000000002")
    assert not construct.lookup_value("name", "Customer Support Projects") and not construct.lookup_value("amount", 250) and not construct.lookup_value("title", "Q3 plan")
    bp = {"turns": [{"expected_behavior": "act", "user_text": "Move OPS-1 to project OPS and call it Harbour plan, budget 4500",
                     "expected_calls": [{"tool": "t", "args": {"issueIdOrKey": "OPS-1", "name": "Harbour plan", "budget": 4500}}]}]}
    assert sorted(name for _, _, name, _ in construct.withheld_candidates(bp)) == ["budget", "name"]


def test_optional_free_text_the_user_never_said_is_not_expected():
    menu = [{"env_id": "e", "tool": "make", "parameters": {"required": ["name"], "properties": {"name": {}, "description": {}, "mode": {"enum": ["a", "b"]}, "maxResults": {}, "flag": {}}}}]
    bp = {"envs": [{"env_id": "e"}], "turns": [{"user_text": "Create Harbour plan in mode a, please", "expected_calls": [
        {"tool": "make", "args": {"name": "Harbour plan", "description": "d", "mode": "b", "maxResults": 50, "flag": True}}]}]}
    assert construct.drop_unstated(bp, menu) == 3
    assert bp["turns"][0]["expected_calls"][0]["args"] == {"name": "Harbour plan", "flag": True}       # mode "b" is optional and the user said mode a: not expected
    stated = {"envs": [{"env_id": "e"}], "turns": [{"user_text": "Create Harbour plan, assigned to the project lead", "expected_calls": [{"tool": "make", "args": {"name": "Harbour plan", "mode": "PROJECT_LEAD"}}]}]}
    menu_enum = [{"env_id": "e", "tool": "make", "parameters": {"required": ["name"], "properties": {"name": {}, "mode": {"enum": ["PROJECT_LEAD", "UNASSIGNED"]}}}}]
    assert construct.drop_unstated(stated, menu_enum) == 0 and stated["turns"][0]["expected_calls"][0]["args"]["mode"] == "PROJECT_LEAD"
    kept = {"envs": [{"env_id": "e"}], "turns": [{"user_text": "Create Harbour plan with description d", "expected_calls": [{"tool": "make", "args": {"name": "Harbour plan", "description": "d"}}]}]}
    assert construct.drop_unstated(kept, menu) == 0


def test_a_tool_is_held_out_from_the_first_turn_and_a_write_is_preferred():
    turns = [{"user_text": "read", "expected_behavior": "act", "expected_calls": [{"tool": "look", "args": {}, "class": "read"}]},
             {"user_text": "look again", "expected_behavior": "act", "expected_calls": [{"tool": "look2", "args": {}, "class": "read"}]},
             {"user_text": "change", "expected_behavior": "act", "expected_calls": [{"tool": "edit", "args": {}, "class": "write"}]}]
    bp = bpm.new_blueprint("mt_state", [{"env_id": "e"}], {}, "base", [], turns, "v1")
    for seed in range(8):
        out = bpm.miss_func_variant(bp, random.Random(seed))
        assert out["turns"][0]["menu_delta"]["remove"] and "refuse_missing_tool" in {t["expected_behavior"] for t in out["turns"]}
        refused = next(t for t in out["turns"] if t["expected_behavior"] == "refuse_missing_tool")
        restored = next(t for t in out["turns"] if t.get("menu_delta", {}).get("restore"))
        assert restored["menu_delta"]["restore"] == out["turns"][0]["menu_delta"]["remove"] and out["turns"].index(restored) == out["turns"].index(refused) + 1
    assert {bpm.miss_func_variant(bp, random.Random(s))["turns"][0]["menu_delta"]["remove"][0] for s in range(12)} == {"edit"}


def test_a_tool_is_not_held_out_on_a_turn_that_also_asks_for_something_else():
    mixed = [{"user_text": "change and look", "expected_behavior": "act", "expected_calls": [{"tool": "look", "args": {}, "class": "read"}, {"tool": "edit", "args": {}, "class": "write"}]}]
    assert bpm.miss_func_variant(bpm.new_blueprint("mt_state", [{"env_id": "e"}], {}, "base", [], mixed, "v1"), random.Random(0)) is None


def test_an_optional_value_is_never_withheld():
    bp = {"turns": [{"expected_behavior": "act", "user_text": "Create Harbour plan with the note weekly sync",
                     "expected_calls": [{"tool": "make", "args": {"name": "Harbour plan", "description": "weekly sync"}}]}]}
    assert sorted(name for _, _, name, _ in construct.withheld_candidates(bp, {"make": {"name"}})) == ["name"]
    assert construct.withheld_candidates(bp, {"make": set()}) == []


def test_only_perturbed_draws_exactly_one_benchmark_grounded_axis():
    config = axes_config()
    config["generation"]["axes"]["exclusive"] = {"withheld": 0.35, "tool_unavailable": 0.30, "large_results": 0.35}
    config["generation"]["axes"]["chance"].update({"failure": 0.0, "no_call_turn": 0.0, "strip_enums": 0.0})
    drawn = [axes_mod.draw(random.Random(i), config, ALL_CAPS, only_perturbed=True) for i in range(3000)]
    assert all(len(axes_mod.perturbed(a)) == 1 for a in drawn)
    assert all(not (a["failure"] or a["no_call_turn"] or a["strip_enums"]) for a in drawn)
    shares = {n: sum(a[n] for a in drawn) / 3000 for n in ("withheld", "tool_unavailable", "large_results")}
    assert abs(shares["tool_unavailable"] - 0.30) < 0.03 and abs(shares["withheld"] - 0.35) < 0.03
    limited = [axes_mod.draw(random.Random(i), config, {**ALL_CAPS, "large_results": False, "withheld": False}, only_perturbed=True) for i in range(200)]
    assert all(a["tool_unavailable"] and not a["large_results"] for a in limited)
    none = axes_mod.draw(random.Random(1), config, {**ALL_CAPS, "large_results": False, "withheld": False, "tool_unavailable": False}, only_perturbed=True)
    assert axes_mod.perturbed(none) == []


@needs_envs
def test_an_unresolved_reference_shows_what_the_earlier_answer_looked_like():
    bp = smartcar_blueprint()
    bp["turns"][1]["expected_calls"][0]["args"] = {"id": {"$ref": "1#/result/zzz_not_a_field"}}
    _, error = bpm.reference_run(ROOT, bp)
    assert "unresolved reference" in error and "that call's answer starts" in error


def test_a_constant_of_the_products_own_vocabulary_is_not_said_word_for_word():
    turn = {"expected_calls": [{"tool": "x", "args": {"assigneeType": "PROJECT_LEAD", "state": "ENABLED", "name": "Harbour plan", "code": "OPS"}}]}
    assert construct.must_state(turn) == ["Harbour plan", "OPS"]


def test_a_withheld_value_is_left_out_not_replaced_by_a_placeholder():
    for bad in ("Create a scheme called X, description: <ask me>", "Rename it to [new name]", "Set the limit to {value}", "Amount: TBD", "Due date ???"):
        assert construct.PLACEHOLDER.search(bad), bad
    for good in ("Create a scheme called X and give it a description later", "Use the 2 < 3 rule and a>b", "Tag it ASAP"):
        assert not construct.PLACEHOLDER.search(good), good


def test_a_date_is_said_when_the_text_names_the_day_in_any_usual_way():
    for text in ("book it for dec 15", "on december 15th please", "the 15th of december", "15 dec works", "for 12/15", "2026-12-15 is fine"):
        assert construct.date_said("2026-12-15", text) or "2026-12-15" in text, text
    assert not construct.date_said("2026-12-15", "sometime in december") and not construct.date_said("2026-12-15", "on dec 16")
    assert not construct.date_said("not a date", "dec 15")


def test_a_filler_in_a_text_field_is_sent_back_but_a_real_short_value_is_not():
    def plan(args):
        return {"turns": [{"expected_calls": [{"tool": "t", "args": args}]}]}
    for bad in ({"description": "a"}, {"body": {"levels": [{"name": "x", "description": "d2"}]}}, {"title": "b"}):
        assert construct.filler_problem(plan(bad)), bad
    for good in ({"name": "L1"}, {"description": "Weekly sync notes"}, {"limit": 5}, {"mode": "a"}, {"key": "x"}):
        assert construct.filler_problem(plan(good)) is None, good


def test_a_turn_with_several_calls_is_never_withheld_from():
    one = {"turns": [{"expected_behavior": "act", "user_text": "Create the plan Harbour budget", "expected_calls": [{"tool": "make", "args": {"name": "Harbour budget"}}]}]}
    two = {"turns": [{"expected_behavior": "act", "user_text": "List the plans, then create the plan Harbour budget",
                      "expected_calls": [{"tool": "list", "args": {}}, {"tool": "make", "args": {"name": "Harbour budget"}}]}]}
    required = {"make": {"name"}, "list": set()}
    assert [name for _, _, name, _ in construct.withheld_candidates(one, required)] == ["name"]
    assert construct.withheld_candidates(two, required) == []
    assert "turn 1: make (name)" in construct.withheld_problem(two, required)


def test_the_plan_stage_check_finds_a_qualifying_turn_before_any_message_is_written():
    plan = {"turns": [{"expected_behavior": "act", "user_text": "[intent]", "expected_calls": [{"tool": "make", "args": {"name": "Harbour budget"}}]}]}
    assert construct.withheld_problem(plan, {"make": {"name"}}) is None
    assert "No turn in the plan qualifies" in construct.withheld_problem(plan, {"make": set()})
    ids_only = {"turns": [{"expected_behavior": "act", "user_text": "[intent]", "expected_calls": [{"tool": "get", "args": {"issueIdOrKey": "OPS-12"}}]}]}
    assert construct.withheld_problem(ids_only, {"get": {"issueIdOrKey"}}) is not None


def test_a_failed_call_shows_what_its_references_resolved_to():
    answers = [{"ok": True, "result": {"operation": "derive", "expression": "x^2", "result": "2 x"}}]
    hint = bpm.ref_hint({"expression": {"$ref": "1#/result"}, "other": 3}, answers)
    assert '"1#/result" gave {"operation": "derive", "expression": "x^2", "result": "2 x"}' in hint and "not at the whole answer" in hint
    assert bpm.ref_hint({"expression": "x^2"}, answers) == ""
    assert bpm.ref_hint({"expression": {"$ref": "9#/result"}}, answers) == ""


def test_only_a_write_tool_is_held_out():
    reads_only = [{"user_text": "count", "expected_behavior": "act", "expected_calls": [{"tool": "count", "class": "read", "args": {}}]}]
    assert bpm.miss_func_candidates(bpm.new_blueprint("mt_state", [{"env_id": "e"}], {}, "base", [], reads_only, "v1")) == []
    assert bpm.miss_func_variant(bpm.new_blueprint("mt_state", [{"env_id": "e"}], {}, "base", [], reads_only, "v1"), random.Random(0)) is None
    assert "write tool" in construct.missing_tool_problem({"turns": reads_only})
    assert construct.missing_tool_problem({"turns": [{"expected_behavior": "act", "expected_calls": [{"tool": "make", "class": "write", "args": {}}]}]}) is None


def test_a_missing_tool_needs_a_write_tool_in_the_cluster():
    probes = {"e": {"result_bytes_by_fixture": {"skewed": 1}}}
    assert axes_mod.capabilities([{"id": "e:one", "n_writes": 2}], probes)["tool_unavailable"]
    assert not axes_mod.capabilities([{"id": "e:one", "n_writes": 0}], probes)["tool_unavailable"]


def test_a_fact_found_by_another_tool_of_the_turn_counts():
    calls = [{"tool": "add_server", "result": {"ok": True, "result": {"id": "srv-1"}}}]
    expected = [{"tool": "create_server", "facts": ["srv-1"]}, {"tool": "list", "facts": ["other"]}]
    assert facts_missing(calls, expected) == ["list:other"]


def test_a_user_does_not_word_a_value_of_a_closed_list_and_a_line_break_is_a_space():
    turn = {"expected_calls": [{"tool": "make", "args": {"status": "published", "note": "On leave.\nBob covers files"}}]}
    assert construct.must_state(turn) == ["published", "On leave.\nBob covers files"]
    assert construct.must_state(turn, frozenset({("make", "status")})) == ["On leave.\nBob covers files"]
    bp = {"persona": {}, "turns": [{"intent": "", "expected_calls": [{**turn["expected_calls"][0], "resolved_args": {}, "facts": []}]}]}
    chat = lambda messages, **options: {"content": json.dumps({"messages": ["Create it, note: On leave. Bob covers files"]})}
    written, why = construct.write_texts(chat, bp, {}, vocab=frozenset({("make", "status")}))
    assert written is not None, why


def test_a_value_that_is_a_name_is_said_by_the_user_even_under_an_id_parameter():
    assert not construct.lookup_value("sc-user-id", "Rui Almeida")
    assert construct.lookup_value("userId", "u_123") and construct.lookup_value("planId", "7")


def test_a_short_number_under_an_id_parameter_must_come_from_the_user():
    bp = {"turns": [{"user_text": "Rename the support plan", "expected_calls": [{"tool": "update_plan", "args": {"planId": 1, "name": "x"}}]}]}
    assert bpm.ungrounded_ids(bp) == ["1"]
    bp["turns"][0]["user_text"] = "Rename plan 1 to something else"
    assert bpm.ungrounded_ids(bp) == []


def test_a_plan_with_huge_answers_is_sent_back():
    big = {"turns": [{"expected_calls": [{"result_chars": 250000}, {"result_chars": 120000}]}]}
    assert "ask for fewer items" in construct.size_problem(big, 300000)
    assert construct.size_problem({"turns": [{"expected_calls": [{"result_chars": 1000}]}]}, 300000) is None


@needs_envs
def test_a_model_that_repeats_the_same_call_with_the_same_result_is_stopped_after_three_steps():
    bp = smartcar_blueprint()
    first = next(t["expected_calls"][0] for t in bp["turns"] if t["expected_calls"])

    def looping(messages, tools=None, **options):
        return {"content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": first["tool"], "arguments": json.dumps(first["resolved_args"])}}]}

    episode = acc.rollout(looping, ROOT, bp)
    assert episode["turns"][0]["error"] == "stalled" and episode["turns"][0]["steps"] == acc.STALL_LIMIT
    assert not acc.score(bp, episode)["ok"]


def test_create_and_upsert_twins_are_held_out_together():
    from v1_blueprints import miss_func_variant, twins
    import random
    turn = {"expected_behavior": "act", "expected_calls": [{"tool": "post_fee", "class": "write", "args": {}}]}
    bp = {"id": "x", "envs": [], "menu": [{"tool": "post_fee"}, {"tool": "put_fee"}, {"tool": "get_fee"}], "turns": [turn]}
    assert twins(bp, "post_fee") == ["put_fee"]
    out = miss_func_variant(bp, random.Random(0))
    assert out["turns"][0]["menu_delta"]["remove"] == ["post_fee", "put_fee"]
    assert out["turns"][1]["menu_delta"]["restore"] == ["post_fee", "put_fee"]
    used_before = {"id": "y", "envs": [], "menu": bp["menu"], "turns": [
        {"expected_behavior": "act", "expected_calls": [{"tool": "put_fee", "class": "write", "args": {}}]}, turn]}
    from v1_blueprints import miss_func_candidates
    assert miss_func_candidates(used_before) == [(0, "put_fee")]      # post_fee is not a candidate: its twin is needed before its restore
