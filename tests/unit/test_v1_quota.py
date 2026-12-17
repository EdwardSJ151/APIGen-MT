import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import v1_quota as q  # noqa: E402

SETTINGS = {"scale": 10, "min": 30, "max": 120, "give_up_after": 20, "give_up_yield": 0.05, "attempt_cap_factor": 12,
            "shares": {"plain": 0.25, "withheld": 0.25, "tool_unavailable": 0.25, "large_results": 0.25}}
ALL = {"plain", "withheld", "tool_unavailable", "large_results"}


def run(quota, yields, rng):
    """Attempts one after another until the quota stops handing them out; `yields`: kind -> chance an attempt is accepted."""
    indexes = []
    while (pick := quota.next()) is not None:
        kind, index = pick
        indexes.append(index)
        quota.report(kind, rng.random() < yields[kind])
    return indexes


def test_target_grows_with_the_write_tools_within_bounds():
    assert q.target_of(SETTINGS, 0) == 30 and q.target_of(SETTINGS, 9) == 30 and q.target_of(SETTINGS, 100) == 100 and q.target_of(SETTINGS, 995) == 120


def test_the_target_is_met_and_each_kind_gets_its_share(tmp_path):
    quota = q.Quota(tmp_path, 80, ALL, SETTINGS)
    run(quota, {k: 0.5 for k in ALL}, random.Random(1))
    assert sum(quota.accepted.values()) >= 80
    assert all(abs(quota.accepted[k] - 20) <= 5 for k in ALL), dict(quota.accepted)


def test_a_kind_that_never_passes_is_dropped_and_the_others_fill_its_share(tmp_path):
    quota = q.Quota(tmp_path, 60, ALL, SETTINGS)
    run(quota, {"plain": 0.6, "withheld": 0.0, "tool_unavailable": 0.6, "large_results": 0.6}, random.Random(2))
    assert quota.accepted["withheld"] == 0 and quota.dropped("withheld")
    assert sum(quota.accepted.values()) >= 60
    assert quota.attempts["withheld"] <= SETTINGS["give_up_after"] + 4        # tried until the evidence was in, then left alone


def test_a_kind_an_env_cannot_do_is_never_tried(tmp_path):
    quota = q.Quota(tmp_path, 40, {"plain", "tool_unavailable"}, SETTINGS)
    run(quota, {k: 0.7 for k in ALL}, random.Random(3))
    assert set(quota.attempts) <= {"plain", "tool_unavailable"} and sum(quota.accepted.values()) >= 40


def test_attempts_stop_at_the_cap_when_nothing_passes(tmp_path):
    quota = q.Quota(tmp_path, 30, ALL, SETTINGS)
    run(quota, {k: 0.0 for k in ALL}, random.Random(4))
    assert sum(quota.attempts.values()) <= SETTINGS["attempt_cap_factor"] * 30


def test_a_resumed_quota_continues_and_never_reuses_an_attempt_number(tmp_path):
    first = q.Quota(tmp_path, 100, ALL, SETTINGS)
    seen = []
    for _ in range(25):
        kind, index = first.next()
        seen.append(index)
        first.report(kind, True)
    second = q.Quota(tmp_path, 100, ALL, SETTINGS)
    assert sum(second.accepted.values()) == 25
    rest = run(second, {k: 1.0 for k in ALL}, random.Random(5))
    assert not set(seen) & set(rest) and sum(second.accepted.values()) >= 100


def test_concurrent_attempts_are_spread_over_the_kinds(tmp_path):
    quota = q.Quota(tmp_path, 100, ALL, SETTINGS)
    handed = [quota.next()[0] for _ in range(8)]              # eight attempts in flight at once, none reported yet
    assert {k: handed.count(k) for k in ALL} == {k: 2 for k in ALL}


def test_a_family_with_its_own_kinds_is_scheduled_the_same_way(tmp_path):
    kinds = {"simple": 1, "multiple": 1, "parallel": 1, "parallel_multiple": 1}
    quota = q.Quota(tmp_path, 40, set(kinds), {**SETTINGS, "shares": kinds})
    run(quota, {k: 0.8 for k in kinds}, random.Random(6))
    assert sum(quota.accepted.values()) >= 40 and set(quota.attempts) == set(kinds)
    assert all(abs(quota.accepted[k] - 10) <= 4 for k in kinds), dict(quota.accepted)
