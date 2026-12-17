"""Capability axes: what varies from one episode to the next, drawn before anything is built.

Each axis has a plain value (the user gives everything, no tool is missing, results are small, nothing fails) and a
perturbed one. The chances are in `configs/v1.json` (`generation.axes`); they are proposals to be set by the pilot,
not taken from any benchmark's category counts. The draw is deterministic for a seed.
"""

from __future__ import annotations

# axes that are decided before the plan is made (they change which calls the plan holds) and axes that are exact transforms of a
# validated base (v1_cli.apply_transforms); the menu and enum stripping change only what the model is shown
PLAN_AXES = ("failure", "large_results")
TRANSFORM_AXES = ("withheld", "tool_unavailable", "no_call_turn", "strip_enums")
BOOLEAN_AXES = (*PLAN_AXES, *TRANSFORM_AXES)
PERTURBATIONS = ("withheld", "tool_unavailable", "large_results")          # the axes with a counterpart in the benchmarks' multi-turn categories


def capabilities(conglomerates, probes):
    """Which axes the chosen conglomerate(s) can support: an axis that cannot be applied is drawn plain and counted.
    `conglomerates`: the chosen conglomerate dicts; `probes`: env_id -> probe."""
    caps = {name: True for name in BOOLEAN_AXES}
    caps["large_results"] = all("skewed" in probes[c["id"].split(":")[0]]["result_bytes_by_fixture"] for c in conglomerates)
    caps["withheld"] = any(c.get("miss_param_tools") for c in conglomerates)
    caps["tool_unavailable"] = all(c.get("n_writes", 0) > 0 for c in conglomerates)          # only a write tool is held out: a read has stand-ins
    return caps


def draw(rng, config, caps, force=None, only_perturbed=False):
    """One episode's axis values. `force`: axis -> value, used by the smoke test to exercise every code path (it must be allowed by `caps`).
    Returns {axis: value, ..., "depth": int, "menu": str, "disclosure": str, "blocked": [axes drawn perturbed that the env cannot do]}."""
    settings = config["generation"]["axes"]
    force = force or {}
    out, blocked = {}, []
    for name in BOOLEAN_AXES:                       # a fixed order, so the random stream is the same whatever `caps` says
        wanted = rng.random() < settings["chance"][name]
        if name in force:
            if force[name] and not caps[name]:
                raise ValueError(f"axis {name} is forced but this env cannot support it")
            wanted = bool(force[name])
        if wanted and not caps[name]:
            blocked.append(name)
            wanted = False
        out[name] = wanted
    if only_perturbed and not force:                # exactly one of the axes with a benchmark counterpart, as in BFCL's separate categories
        choices = {n: w for n, w in settings["exclusive"].items() if caps[n]}
        chosen = pick(rng, choices) if choices else None
        for name in settings["exclusive"]:
            out[name] = name == chosen
        blocked = [n for n in settings["exclusive"] if not caps[n]]
    out["depth"] = pick_depth(rng, settings["depth"])
    out["menu"] = pick(rng, settings["menu"])
    out["disclosure"] = pick(rng, settings["disclosure"])
    for name in ("depth", "menu", "disclosure"):
        if name in force:
            out[name] = force[name]
    out["blocked"] = blocked
    return out


def pick(rng, shares):
    """A key of `shares` ({name: weight}) chosen by weight, in sorted key order."""
    keys = sorted(shares)
    return rng.choices(keys, weights=[shares[k] for k in keys])[0]


def pick_depth(rng, table):
    """A call count from [[low, high, share], ...]."""
    value, total = rng.random() * sum(share for _, _, share in table), 0.0
    for low, high, share in table:
        total += share
        if value <= total:
            return rng.randint(low, high)
    return table[-1][1]


def perturbed(axes):
    """The axes of one episode that change what the model must do (not the menu, enum stripping, disclosure or depth)."""
    return [n for n in BOOLEAN_AXES if axes.get(n) and n != "strip_enums"]
