"""The house-cleaning generation pieces: the coverage rules, the focus check, the no-snippet view and the web-search question checks."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import v1_acceptance as acceptance  # noqa: E402
import v1_construct as construct  # noqa: E402
import v1_coverage as coverage  # noqa: E402
import v1_web as web  # noqa: E402

SETTINGS = {"target": 0.6, "focus_tools": 2, "unreachable_after": 2, "min_attempts": 5, "attempts_per_missing_tool": 2}
PROBE = {"tools": {n: {} for n in ("a", "b", "c", "d", "e")}}


def arm(name, clusters):
    return {"name": name, "congs": {"env": {"conglomerates": [{"id": cid, "families": ["mt_state"], "tools": tools} for cid, tools in clusters]}}}


def episode(*tools, ok=True):
    return {"calls": [{"tool": t, "env_id": "env", "result": {"ok": ok}} for t in tools]}


def test_coverage_keeps_only_episodes_with_a_new_tool(tmp_path):
    cov = coverage.Coverage("env", PROBE, {"env": {"tools": ["a"]}}, tmp_path, [arm("A", [("x", ["a", "b"])])], SETTINGS)
    assert cov.accept(episode("a")) is not None                  # nothing new
    assert cov.accept(episode("b", ok=False)) is not None        # a new tool that failed does not count
    assert cov.accept(episode("a", "b")) is None and cov.used == {"a", "b"}
    assert cov.accept(episode("b")) is not None                  # b is no longer new


def test_coverage_targets_unused_tools_of_thin_clusters_and_respects_the_arm(tmp_path):
    used = {"env": {"tools": ["a"], "clusters": {"busy": 50}}}
    arms = [arm("A", [("busy", ["a", "b"]), ("thin", ["a", "c"])]), arm("B", [("onlyb", ["a"])])]
    cov = coverage.Coverage("env", PROBE, used, tmp_path, arms, SETTINGS)
    rng = random.Random(0)
    picks = [cov.pick(arms[0], rng)[0]["id"] for _ in range(200)]
    assert picks.count("thin") > 150                             # weight 1/(1+0) against 1/(1+50)
    assert cov.pick(arms[1], rng) is None                        # arm B's clusters hold no unused tool


def test_coverage_sets_aside_a_tool_that_keeps_failing_and_stops_at_the_target(tmp_path):
    arms = [arm("A", [("x", ["a", "b", "c", "d", "e"])])]
    cov = coverage.Coverage("env", PROBE, {"env": {"tools": ["a"]}}, tmp_path, arms, SETTINGS)
    cluster = arms[0]["congs"]["env"]["conglomerates"][0]
    cov.report(arms[0], cluster, ["e"], False)
    cov.report(arms[0], cluster, ["e"], False)
    assert "e" in cov.unreachable and "e" not in cov.open_tools()
    assert not cov.done()
    cov.accept(episode("b", "c"))
    assert cov.done()                                            # 3 of 5 tools = 60%
    saved = cov.save()
    again = coverage.Coverage("env", PROBE, {"env": {"tools": ["a"]}}, tmp_path, arms, SETTINGS)
    assert again.used == set(saved["used"]) and again.unreachable == {"e"}


def test_focus_problem_needs_a_successful_call_of_a_focus_tool():
    bp = {"turns": [{"expected_calls": [{"tool": "t1"}, {"tool": "t2", "expect_error": True}]}]}
    assert construct.focus_problem(bp, None) is None
    assert construct.focus_problem(bp, {"env": ["t1"]}) is None
    assert construct.focus_problem(bp, {"env": ["t2"]})          # only an expected error


def test_without_snippets_keeps_titles_and_links_only():
    result = {"ok": True, "result": {"query": "q", "answer": "x", "results": [{"url": "u", "title": "t", "content": "c", "raw_content": "r", "score": 1}]}}
    view = acceptance.without_snippets(result)
    assert view["result"]["results"] == [{"url": "u", "title": "t"}] and view["result"]["answer"] is None
    assert acceptance.without_snippets({"ok": False, "error": {}}) == {"ok": False, "error": {}}


def test_web_question_must_not_name_pages_by_label():
    pages = [{"title": t, "text": text} for t, text in (("Alpha", "alpha links beta"), ("Beta", "beta links gamma"), ("Gamma", "gamma city has 41,000 people"))]
    assert web.check("Which population does the place that Page B describes have?", "41,000", pages) == "the question names a page by its label"
    assert web.check("Which population does the town mentioned in the alpha guide have?", "41,000", pages) is None


def test_shared_numbers_and_times_do_not_count_as_repeated_anchors():
    from v1_memory import distinctive
    kept = distinctive({"three", "07 45 am", "250 mg", "12", "bellamy road", "dexcom", "kv 58210", "qr 7381", "912 446 807", "hector"})
    assert kept == {"bellamy road", "dexcom", "kv 58210", "qr 7381", "912 446 807", "hector"}


def test_chain_questions_with_a_shortcut_or_vague_link_are_rejected():
    from v1_web import shortcut
    def judge(shortcut_, vague):
        return lambda messages, **_: {"content": json.dumps({"shortcut": shortcut_, "vague_link": vague, "why": ""})}
    assert shortcut(judge(False, False), "q") is None
    assert shortcut(judge(True, False), "q") == "a later step is found without the chain"
    assert shortcut(judge(False, True), "q") == "a step is tied by a vague link"
    assert shortcut(lambda messages, **_: {"content": "no json"}, "q") == "chain check not valid"
