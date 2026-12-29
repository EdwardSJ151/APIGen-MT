"""Env probe: which tools of an env can be called successfully, which tool feeds which, and whether reads move state.

Deterministic and CPU-only. Every call runs on a clone of a freshly reset env after replaying the recipe (the calls that
created the values it uses), so a reported edge `A -> B` means B really succeeded with a value that A produced.

    python src/v1_probe.py --env a015_zulip            # one env
    python src/v1_probe.py --all                       # the envs of configs/v1.json
"""

from __future__ import annotations

import argparse
import os
import copy
import hashlib
import importlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .v1_envs import (changed_rows, is_plumbing, load_config, run_step, load_env, minimal_value, multistep_root, norm,
                          resolve_tools, singular)
else:
    from v1_envs import (changed_rows, is_plumbing, load_config, run_step, load_env, minimal_value, multistep_root, norm,
                         resolve_tools, singular)

ID_WORDS = {"id", "ids", "key", "uuid", "slug", "code", "or"}
ID_FIELDS = {"id", "key", "uuid", "slug", "name", "code", "number", "ref"}
MAX_PER_KIND = 16
MAX_PER_PRODUCER = 4
GATED = re.compile(r"not enabled for your account|feature is unavailable|contact sales|not available (in|for|on)|requires? (a )?(paid|upgrade|plan)|upgrade your plan", re.I)
WRAP = {"data", "attributes", "result", "results", "items", "response", "body", "meta", "payload", "values", "value", "content", "list", "records", "entries", "nodes", "edges", "docs", "doc"}
MAX_ATTEMPTS_PER_TOOL = 14


def stems(param, path=None):
    """Entity kinds a parameter may name, best first: `signalCode` -> signal, `sc-user-id` -> scuser, user.
    A bare `id` takes the path segment before it."""
    name = norm(param)
    if name in ID_FIELDS or name == "idorkey":
        if path:
            segments = path.split("#")[0].strip("/").split("/")
            for i, segment in enumerate(segments):
                if segment.strip("{}") == param and i > 0:
                    return [singular(segments[i - 1].strip("{}"))]
        return []
    words = [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+", param)]
    while words and words[-1] in ID_WORDS and len(words) > 1:
        words.pop()
    if len(words) == len(re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+", param)):
        return []
    out = [singular("".join(words))]
    if len(words) > 1:
        out += [singular(words[-1])]
    return list(dict.fromkeys(out))


def stem(param, path=None):
    found = stems(param, path)
    return found[0] if found else None


def resource_kind(tool):
    """The entity kind a tool is about: the last literal path segment, else the noun of its name."""
    if tool.path and "/" in tool.path:
        segments = [s for s in tool.path.split("#")[0].strip("/").split("/") if s and not s.startswith("{")]
        segments = [s for s in segments if not re.fullmatch(r"v\d+\w*|api|rest|ocs|v2\.php|index\.php|remote\.php|\d+", s)]
        if segments:
            return singular(segments[-1])
    parts = tool.name.split("_")
    return singular(parts[-1] if len(parts) > 1 else parts[0])


class Pool:
    """Typed values found in the world and in answers: kind -> [(value, producer, recipe)]."""

    def __init__(self, preferred=None):
        self.kinds = defaultdict(list)
        self.preferred = preferred or {}                    # kind -> values to try first (an online vehicle, not the sleeping one the sort would pick)

    def add(self, kind, value, producer, recipe):
        if not kind or value in ("", None) or isinstance(value, bool):
            return
        bucket = self.kinds[kind]
        if len(bucket) < MAX_PER_KIND and sum(1 for _, p, _ in bucket if p == producer) < MAX_PER_PRODUCER \
                and not any(v == value and p == producer for v, p, _ in bucket):
            bucket.append((value, producer, tuple(recipe)))

    def lookup(self, names, limit):
        """Up to `limit` entries for the first of `names` that has any: seed values first, then by producer name.
        A name with no exact kind falls back to the kind it ends with or that ends with it (`usergroup` / `customerusergroup`)."""
        for fuzzy in (False, True):
            for name in names:
                if not name:
                    continue
                kinds = [name] if not fuzzy else sorted(k for k in self.kinds if min(len(k), len(name)) >= 4
                                                        and (k.endswith(name) or name.endswith(k)) and k != name)
                for kind in kinds:
                    if self.kinds.get(kind):
                        first = self.preferred.get(kind, ())
                        secret = kind.endswith(("key", "token", "secret", "password"))        # a credential is the long random string, not the row's display name
                        entries = sorted(self.kinds[kind], key=lambda e: (str(e[0]) not in first, -len(str(e[0])) if secret else 0, e[1] != "seed", e[1], str(e[0])))
                        seen, picked = set(), []
                        for entry in entries:
                            if entry[1] not in seen:
                                seen.add(entry[1])
                                picked.append(entry)
                        for entry in entries:
                            if entry not in picked:
                                picked.append(entry)
                        picked = picked[:limit]
                        return kind, picked
        return None, []

    def harvest(self, result, producer, recipe, kind, parent=""):
        self._walk(result, producer, recipe, kind, 0)

    def _walk(self, node, producer, recipe, kind, depth):
        if depth > 7:
            return
        if isinstance(node, dict):
            own = kind
            declared = node.get("type")
            if "id" in node and isinstance(declared, str) and re.fullmatch(r"[a-z][a-z_\-]{2,30}", declared):
                own = singular(declared)
            for field, value in node.items():
                if isinstance(value, (dict, list)):
                    self._walk(value, producer, recipe, kind if norm(field) in WRAP else singular(field), depth + 1)
                elif isinstance(value, (str, int)) and not isinstance(value, bool) and len(str(value)) <= 120:
                    key = norm(field)
                    self.add(key, value, producer, recipe)
                    for found in stems(field):
                        self.add(found, value, producer, recipe)
                    if key in ID_FIELDS:
                        self.add(own, value, producer, recipe)
        elif isinstance(node, list):
            for item in node[:5]:
                if isinstance(item, (str, int)) and not isinstance(item, bool):
                    self.add(kind, item, producer, recipe)
                else:
                    self._walk(item, producer, recipe, kind, depth + 1)

    def seed(self, snapshot):
        for table, rows in snapshot.items():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and "k" not in row and table not in ("meta", "cases", "catalog"):
                    # a plain table of records (sms77's contacts, groups, api_keys): its id and its identifying fields are entities of that kind
                    row_kind = singular(table)
                    if row.get("id") is not None:
                        self.add(row_kind, row["id"], "seed", ())
                    for field in ("key", "token", "secret", "api_key"):
                        if isinstance(row.get(field), str):
                            self.add(row_kind, row[field], "seed", ())
                    self._walk(row, "seed", (), row_kind, 1)
                    continue
                if not isinstance(row, dict) or "k" not in row:
                    continue
                key = str(row["k"])
                row_kind = singular(table)
                if table == "docs" and "/" in key:
                    kind, ident = key.split("/", 1)
                    row_kind = singular(kind.split("/")[0])
                    self.add(row_kind, ident, "seed", ())
                elif table not in ("account", "cases", "catalog", "docs", "meta") and "/" not in key:
                    self.add(row_kind, key, "seed", ())
                if isinstance(row.get("doc"), dict) and table != "cases":
                    self._walk(row["doc"], "seed", (), row_kind, 1)


def scalar_schema(schema):
    kind = schema.get("type") if isinstance(schema, dict) else None
    kind = kind if isinstance(kind, list) else [kind]
    return not ({"object", "array"} & set(kind)) and "properties" not in schema


def resolve_schema(schema):
    """Collapse oneOf/anyOf (first option) and allOf (merged) so the filler sees one concrete schema."""
    if not isinstance(schema, dict):
        return {}
    for key in ("oneOf", "anyOf"):
        if schema.get(key):
            first = resolve_schema(schema[key][0])
            return {**{k: v for k, v in schema.items() if k != key}, **first}
    if schema.get("allOf"):
        merged = {k: v for k, v in schema.items() if k != "allOf"}
        for part in schema["allOf"]:
            part = resolve_schema(part)
            for k, v in part.items():
                if k in ("properties",):
                    merged[k] = {**merged.get(k, {}), **v}
                elif k in ("required", "x-required"):
                    merged[k] = [*merged.get(k, []), *v]
                else:
                    merged.setdefault(k, v)
        return merged
    return schema


def to_schema_type(value, schema):
    """A pool value in the type the parameter declares (ids are text in one place and integers in another)."""
    kind = schema.get("type") if isinstance(schema, dict) else None
    kinds = kind if isinstance(kind, list) else [kind]
    if isinstance(value, str) and "string" not in kinds and "integer" in kinds and re.fullmatch(r"-?\d+", value):
        return int(value)
    if isinstance(value, int) and not isinstance(value, bool) and kinds and "string" in kinds:
        return str(value)
    if isinstance(value, int) and not isinstance(value, bool) and kinds == ["string"]:
        return str(value)
    return value


def fill_value(schema, name, pool, used, now, depth=0, required=False):
    """A minimal value for a (possibly nested) parameter; id-like leaves come from the pool and are noted in `used`."""
    schema = resolve_schema(schema)
    if not schema or depth > 7:
        return minimal_value(schema, now, name)
    kind_name = schema.get("type")
    kind_name = kind_name[0] if isinstance(kind_name, list) else kind_name
    if kind_name == "object" or (kind_name is None and "properties" in schema):
        props = schema.get("properties", {})
        needed = set(schema.get("required", [])) | set(schema.get("x-required", []))
        if not needed and len(props) <= 4:
            needed = set(props)
        return {key: fill_value(props.get(key, {}), key, pool, used, now, depth + 1, True) for key in props if key in needed}
    if kind_name == "array":
        items = schema.get("items", {})
        if required or schema.get("minItems", 0) > 0 or (stems(name) and isinstance(items, dict) and items.get("type") == "string"):
            return [fill_value(items, name, pool, used, now, depth + 1, True)]
        return []
    if kind_name in (None, "string", "integer") and "enum" not in schema and scalar_schema(schema):
        found, picked = pool.lookup([norm(name), singular(name), *stems(name)], 1)
        if picked:
            used.append((name, picked[0]))
            return to_schema_type(picked[0][0], schema)
    return minimal_value(schema, now, name)


def row_kind(table, key):
    """The entity kind of a row: the part of a docs key before the first slash, else the table name."""
    return key.split("/")[0] if table == "docs" and "/" in key else table


def schema_at(schema, path):
    for part in path:
        schema = resolve_schema(schema)
        if not isinstance(schema, dict):
            return {}
        schema = schema.get("properties", {}).get(part) if isinstance(part, str) else schema.get("items", {})
    return resolve_schema(schema) if isinstance(schema, dict) else {}


def named_fields(text):
    return [m[1] or m[2] or m[3] for m in re.finditer(r"`(\w+)`|'(\w+)'|:(\w+)\b", text) if m[1] or m[2] or m[3]]


def repair(args, tool, message, pool=None, now="2026-11-18T09:00:00Z"):
    """Fix the argument an error message complains about, when the message names it: a time format, a numeric range,
    an empty list, two fields that exclude each other, a field that is absent or blank."""
    text = str(message)
    low = text.lower()
    changed = copy.deepcopy(args)
    names = named_fields(text)
    touched = False

    def visit(node, path):
        nonlocal touched
        schema = resolve_schema(schema_at(tool.schema, path) if path else tool.schema)
        props = schema.get("properties", {})
        if ("not both" in low or "only specify" in low or "mutually exclusive" in low or "cannot be combined" in low) and \
                len([n for n in names if n in node]) >= 2:
            present = [n for n in names if n in node]
            del node[present[-1]]
            touched = True
        if re.search(r"absent|blank|must be present|is required|missing|at least one", low):
            for name in names:
                if name in props and name not in node:
                    node[name] = fill_value(props[name], name, pool or Pool(), [], now, 1, True)
                    touched = True
                    if "at least one" in low:
                        break
        for key in list(node):
            value = node[key]
            here = (*path, key)
            named = norm(key) in norm(text)
            if isinstance(value, dict):
                visit(value, here)
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                for item in value:
                    visit(item, (*here, 0))
            elif "hh:mm" in low and isinstance(value, str) and "time" in key.lower():
                node[key], touched = "09:00", True
            elif named and isinstance(value, (int, float)) and not isinstance(value, bool):
                span = re.search(r"(\d+(?:\.\d+)?)\s*(?:to|-|and)\s*(\d+(?:\.\d+)?)", text)
                if span and float(span[1]) != value:
                    node[key] = int(float(span[1])) if isinstance(value, int) else float(span[1])
                    touched = True
            elif named and value == [] and ("at least one" in low or "required" in low or "blank" in low):
                options = resolve_schema(schema_at(tool.schema, here)).get("items", {}).get("enum")
                node[key], touched = [options[0] if options else "probe"], True

    visit(changed, ())
    return changed if touched else None


def coerce(args, tool):
    """Recorded requests carry query values as text; the env takes the schema's types."""
    out = dict(args)
    for key, value in args.items():
        kind = (tool.props.get(key) or {}).get("type")
        kinds = kind if isinstance(kind, list) else [kind]
        if isinstance(value, str) and "string" not in kinds:
            if "boolean" in kinds and value.lower() in ("true", "false"):
                out[key] = value.lower() == "true"
            elif "integer" in kinds and re.fullmatch(r"-?\d+", value):
                out[key] = int(value)
            elif "number" in kinds and re.fullmatch(r"-?\d+(\.\d+)?", value):
                out[key] = float(value)
            elif "array" in kinds:
                out[key] = value.split(",")
    return out


def dig(data, dotted):
    for part in dotted.split("."):
        if isinstance(data, list):
            data = data[int(part)] if part.lstrip("-").isdigit() and -len(data) <= int(part) < len(data) else None
        elif isinstance(data, dict):
            data = data.get(part)
        else:
            return None
    return data


def substitute(value, saved):
    if isinstance(value, str):
        whole = re.fullmatch(r"\$(\w+)", value)
        if whole and whole[1] in saved:
            return saved[whole[1]]
        return re.sub(r"\$(\w+)", lambda m: str(saved.get(m[1], m[0])), value)
    if isinstance(value, list):
        return [substitute(v, saved) for v in value]
    if isinstance(value, dict):
        return {k: substitute(v, saved) for k, v in value.items()}
    return value


def template_regex(template):
    return re.compile(re.sub(r"\\\{(\w+)\\\}", r"(?P<\1>[^/]+)", re.escape(template.split("#")[0])))


class Probe:
    def __init__(self, root, env_id, config, fixture="normal"):
        self.root, self.env_id, self.config, self.fixture = Path(root), env_id, config, fixture
        self.settings = config["probe"]
        self.tools = resolve_tools(root, env_id, config["envs"].get(env_id, {}).get("omit", ()))
        self.base = load_env(root, env_id, fixture, self.settings["seed"])
        if self.base is None:
            raise ValueError(f"{env_id} has no fixture {fixture}")
        self.now = str(self.base.state_snapshot().get("meta", {}).get("now", "2026-11-18T09:00:00Z"))
        self.pool = Pool(config["envs"].get(env_id, {}).get("prefer", {}))
        self.fixed = config["envs"].get(env_id, {}).get("fixed", {})       # parameter -> value every tool that declares it takes (Stack Exchange's `site`)
        self.aliases = config["envs"].get(env_id, {}).get("aliases", {})   # parameter (normalised) -> pool kind, for a credential header the name does not reveal (bunq's X-Bunq-Client-Authentication is a session token)
        self.pool.seed(self.base.state_snapshot())
        self.stats = {name: {"reachable": False, "via": None, "errors": Counter(), "error_sample": None, "attempts": 0,
                             "wrote": None, "recipe": None, "args": None, "result_bytes": None, "alts": []} for name in self.tools}
        self.edges = defaultdict(set)
        self.tried = set()
        self.routes = [(name, tool.method, template_regex(tool.path)) for name, tool in self.tools.items() if tool.method and tool.path]

    # ---- execution helpers
    def fresh(self, recipe):
        env = self.base.clone()
        for name, args in recipe:
            if not run_step(env, name, copy.deepcopy(args)).get("ok"):
                return None
        return env

    def attempt(self, name, args, recipe, want_diff):
        env = self.fresh(recipe)
        if env is None:
            return None, "recipe_failed", None
        before = env.state_snapshot() if want_diff else None
        try:
            result = env.execute(name, copy.deepcopy(args))
        except Exception as error:
            return None, f"crash:{type(error).__name__}", None
        diff = changed_rows(before, env.state_snapshot()) if want_diff and result.get("ok") else None
        return result, None, diff

    def record_failure(self, name, result, reason):
        stat = self.stats[name]
        if result is not None:
            error = result.get("error") or {}
            kind = error.get("type", "error") if isinstance(error, dict) else "error"
            message = error.get("message", "") if isinstance(error, dict) else str(error)
        else:
            kind, message = reason, ""
        stat["errors"][kind] += 1
        if stat["error_sample"] is None:
            stat["error_sample"] = str(message)[:160]

    def record_success(self, name, args, recipe, result, diff, via, producers):
        stat = self.stats[name]
        for param, kind, producer in producers:
            self.edges[(producer, name, param)].add(kind)
        if stat["reachable"]:
            if args != stat["args"] and len(stat["alts"]) < 3 and not any(a["args"] == args for a in stat["alts"]):
                stat["alts"].append({"args": args, "recipe": [list(c) for c in recipe]})
            return
        tool = self.tools[name]
        stat.update(reachable=True, via=via, recipe=[list(c) for c in recipe], args=args)
        stat["result_bytes"] = len(json.dumps(result.get("result"), default=str))
        content = [d for d in (diff or []) if d[0] != "meta"]
        stat["wrote"] = len(content)
        stat["clock_only"] = bool(diff) and not content
        full = tuple(recipe) + ((name, args),)
        if len(full) <= self.settings["max_recipe_calls"]:
            self.pool.harvest(result.get("result"), name, full, resource_kind(tool))
            for table, key, change in content:
                if change == "added" and table == "docs" and "/" in key:
                    kind, ident = key.split("/", 1)
                    self.pool.add(singular(kind.split("/")[0]), ident, name, full)

    # ---- recorded flows: real call chains as recipes
    def run_flows(self):
        directory = self.config["envs"][self.env_id].get("flows")
        if not directory:
            return 0
        folder = Path(self.root) / "tests" / "envs" / directory
        count = 0
        for scenario in sorted(folder.glob("*.json")):
            if scenario.name.endswith(".oracle.json"):
                continue
            plan = json.loads(scenario.read_text())
            if not isinstance(plan, dict):
                continue
            env, saved, recipe = self.base.clone(), {}, []
            for step in plan.get("steps", []):
                path = substitute(step.get("path", ""), saved)
                match = self.route_of(step.get("method"), path)
                if match is None:
                    continue
                name, params = match
                tool = self.tools[name]
                body = substitute(step.get("body"), saved)
                body_arg = step.get("body_arg") or plan.get("body_arg")
                args = dict(substitute(step.get("query") or {}, saved))
                if isinstance(body, dict) and body:
                    if body_arg:
                        args[body_arg] = body
                    elif "body" in tool.props and not (set(body) & set(tool.props)):
                        args["body"] = body
                    else:
                        args.update(body)
                elif body is not None and body != {}:
                    args["body"] = body
                args.update(params)
                args.update(substitute(step.get("env_args") or {}, saved))
                args = coerce(args, tool)
                try:
                    result = env.execute(name, copy.deepcopy(args))
                except Exception:
                    continue
                if not result.get("ok"):
                    continue
                count += 1
                recipe.append((name, args))
                for tag, dotted in (step.get("save") or {}).items():
                    saved[tag] = dig(result.get("result"), dotted)
                if len(recipe) <= self.settings["max_recipe_calls"]:
                    stat = self.stats[name]
                    if not stat["reachable"]:
                        stat.update(reachable=True, via=f"flow:{scenario.stem}", recipe=[list(c) for c in recipe[:-1]], args=args)
                        stat["result_bytes"] = len(json.dumps(result.get("result"), default=str))
                    self.pool.harvest(result.get("result"), name, tuple(recipe), resource_kind(tool))
        return count

    def route_of(self, method, path):
        best = None
        for name, verb, regex in self.routes:
            if verb != method:
                continue
            found = regex.fullmatch(path)
            if found and (best is None or len(found.groupdict()) < len(best[1])):
                best = (name, found.groupdict())
        return best

    # ---- candidate arguments for one tool
    def candidates(self, name):
        tool = self.tools[name]
        per_param = {}
        body_params = [p for p, v in tool.props.items() if p in ("body", "data") and isinstance(v, dict) and p not in tool.required
                       and tool.method in ("POST", "PUT", "PATCH")]
        for param in [*tool.required, *body_params, *(f for f in self.fixed if f in tool.props and f not in tool.required)]:
            schema = tool.props.get(param, {})
            if param in self.fixed:
                per_param[param] = [("fill", self.fixed[param], [])]
                continue
            names = [*([self.aliases[norm(param)]] if norm(param) in self.aliases else []), norm(param), singular(param), *stems(param, tool.path)]
            kind, picked = self.pool.lookup(names, self.settings["candidates_per_param"])
            if picked and scalar_schema(schema) and "enum" not in schema:
                per_param[param] = [("pool", kind, e) for e in picked]
            else:
                used = []
                value = fill_value(schema, param, self.pool, used, self.now, required=param in tool.required)
                per_param[param] = [("fill", value, used)]
        combos = [({}, [], ())]
        for param, options in per_param.items():
            grown = []
            for args, producers, recipe in combos:
                for option in options:
                    if option[0] == "pool":
                        _, kind, entry = option
                        new_recipe = recipe + tuple(c for c in entry[2] if c not in recipe)
                        grown.append(({**args, param: to_schema_type(entry[0], schema)}, producers + [(param, kind, entry[1])], new_recipe))
                    else:
                        _, value, used = option
                        new_recipe, extra = recipe, []
                        for leaf, entry in used:
                            new_recipe = new_recipe + tuple(c for c in entry[2] if c not in new_recipe)
                            extra.append((leaf, "nested", entry[1]))
                        grown.append(({**args, param: value}, producers + extra, new_recipe))
            combos = grown[: 6]
        extra = []
        for param, schema in tool.props.items():
            if param in tool.required or not scalar_schema(schema) or "enum" in schema or len(extra) >= 2:
                continue
            kind, picked = self.pool.lookup([norm(param), singular(param), *stems(param, tool.path)], 1)
            if picked and (stems(param, tool.path) or norm(param) in ID_FIELDS):
                extra.append((param, kind, picked[0]))
        if extra and combos:
            args, producers, recipe = combos[0]
            for param, kind, entry in extra:
                args = {**args, param: to_schema_type(entry[0], tool.props.get(param, {}))}
                producers = producers + [(param, kind, entry[1])]
                recipe = recipe + tuple(c for c in entry[2] if c not in recipe)
            combos.append((args, producers, recipe))
        return [(a, p, r) for a, p, r in combos if len(r) <= self.settings["max_recipe_calls"]]

    # ---- the fixpoint
    def run(self):
        started = time.time()
        flow_steps = self.run_flows()
        self.budget_hit = False
        for _ in range(self.settings["rounds"]):
            progress = False
            for name in sorted(self.tools):
                if time.time() - started > self.settings["max_seconds"]:
                    self.budget_hit = True
                    break
                stat = self.stats[name]
                if stat["attempts"] >= MAX_ATTEMPTS_PER_TOOL:
                    continue
                for args, producers, recipe in self.candidates(name):
                    key = (name, json.dumps(args, sort_keys=True, default=str), json.dumps(recipe, sort_keys=True, default=str))
                    if key in self.tried or stat["attempts"] >= MAX_ATTEMPTS_PER_TOOL:
                        continue
                    self.tried.add(key)
                    stat["attempts"] += 1
                    result, reason, diff = self.attempt(name, args, recipe, want_diff=not stat["reachable"])
                    for _ in range(3):
                        if result is None or result.get("ok") or stat["reachable"]:
                            break
                        error = result.get("error") or {}
                        fixed = repair(args, self.tools[name], error.get("message", "") if isinstance(error, dict) else error, self.pool, self.now)
                        if fixed is None or fixed == args:
                            break
                        args, stat["attempts"] = fixed, stat["attempts"] + 1
                        self.tried.add((name, json.dumps(args, sort_keys=True, default=str), json.dumps(recipe, sort_keys=True, default=str)))
                        result, reason, diff = self.attempt(name, args, recipe, want_diff=True)
                    if result is not None and result.get("ok"):
                        first = not stat["reachable"]
                        self.record_success(name, args, recipe, result, diff, "pool" if producers else "no_arguments", producers)
                        progress = progress or first
                    else:
                        if not stat["reachable"]:
                            self.record_failure(name, result, reason)
            if not progress or self.budget_hit:
                break
        return flow_steps, time.time() - started

    # ---- drift and result sizes
    def drift(self):
        env = self.base.clone()
        before = env.state_snapshot()
        reads = [n for n in sorted(self.tools) if self.tools[n].cls == "read" and self.stats[n]["reachable"] and not self.stats[n]["recipe"]]
        ran = 0
        for name in reads:
            if env.execute(name, copy.deepcopy(self.stats[name]["args"] or {})).get("ok"):
                ran += 1
        moved = changed_rows(before, env.state_snapshot())
        tables = Counter(f"{t}:{c}" for t, _, c in moved)
        declared = set(getattr(importlib.import_module(f"envs.{self.env_id}.env"), "VOLATILE_KINDS", ()) or ())   # bookkeeping kinds the env says its reads write
        volatile = sorted({row_kind(t, k) for t, k, c in moved if t != "meta" and c in ("added", "removed")} | declared)
        mutating = sorted(n for n in self.tools if self.tools[n].cls == "read" and (self.stats[n].get("wrote") or 0) > 0)
        return {"sequential_reads_run": ran, "rows_changed_by_reads": len([m for m in moved if m[0] != "meta"]),
                "meta_changed": [m[1] for m in moved if m[0] == "meta"], "tables": dict(tables),
                "clock_advances": any(m[0] == "meta" and m[1] in ("now", "clock") for m in moved),
                "read_tools_that_wrote": mutating, "volatile_kinds": volatile,
                "drifting": bool([m for m in moved if m[0] != "meta"]) or bool(mutating) or bool(declared)}

    def measure_fixture(self, fixture):
        env = load_env(self.root, self.env_id, fixture, self.settings["seed"])
        if env is None:
            return None
        sizes = {}
        for name, stat in self.stats.items():
            if not stat["reachable"] or stat["args"] is None:
                continue
            clone = env.clone()
            ok = True
            for call, args in stat["recipe"] or []:
                if not run_step(clone, call, copy.deepcopy(args)).get("ok"):
                    ok = False
                    break
            if ok:
                result = clone.execute(name, copy.deepcopy(stat["args"]))
                if result.get("ok"):
                    sizes[name] = len(json.dumps(result.get("result"), default=str))
        return sizes

    def report(self, flow_steps, seconds):
        tools = {}
        for name, tool in self.tools.items():
            stat = self.stats[name]
            tools[name] = {"class": tool.cls, "method": tool.method, "path": tool.path, "tag": tool.tag, "deprecated": tool.deprecated,
                           "plumbing": is_plumbing(tool), "reachable": stat["reachable"], "via": stat["via"], "attempts": stat["attempts"],
                           "errors": dict(stat["errors"]), "error_sample": stat["error_sample"], "wrote": stat["wrote"],
                           "recipe": stat["recipe"], "args": stat["args"], "alts": stat["alts"], "result_bytes": stat["result_bytes"],
                           "required": tool.required,
                           "params": {p: {"id": bool(stems(p, tool.path)) or norm(p) in ID_FIELDS, "type": v.get("type") if isinstance(v, dict) else None,
                                          "enum": bool(isinstance(v, dict) and v.get("enum"))} for p, v in tool.props.items()}}
        edges = [{"from": a, "to": b, "param": p, "kinds": sorted(k)} for (a, b, p), k in sorted(self.edges.items())]
        for name, entry in tools.items():
            entry["gated"] = (not entry["reachable"] and any(GATED.search(str(entry["error_sample"] or "")) for _ in (0,)))
        eligible = [n for n, t in tools.items() if not t["plumbing"] and not t["deprecated"] and not t["gated"]]
        reach = [n for n in eligible if tools[n]["reachable"]]
        writes = [n for n in eligible if tools[n]["class"] == "write"]
        data = {"env": self.env_id, "fixture": self.fixture, "time_budget_hit": getattr(self, "budget_hit", False), "method_version": self.config["method_version"], "seconds": round(seconds, 1),
                "tools_total": len(tools), "eligible_candidates": len(eligible), "gated_tools": sorted(n for n, t in tools.items() if t["gated"]), "reachable_eligible": len(reach),
                "reachability": round(len(reach) / max(1, len(eligible)), 3),
                "writes_eligible": len(writes), "writes_reachable": len([n for n in writes if tools[n]["reachable"]]),
                "unresolved_tools": len([t for t in self.tools.values() if not t.resolved]), "flow_steps_ok": flow_steps,
                "pool_kinds": {k: len(v) for k, v in sorted(self.pool.kinds.items())}, "edges": edges, "tools": tools,
                "drift": self.drift(), "result_bytes_by_fixture": {self.fixture: {n: t["result_bytes"] for n, t in tools.items() if t["result_bytes"] is not None}}}
        for other in self.settings["fixtures"]:
            if other != self.fixture:
                sizes = self.measure_fixture(other)
                if sizes is not None:
                    data["result_bytes_by_fixture"][other] = sizes
        data["domain_hash"] = hashlib.sha256((Path(self.root) / "envs" / self.env_id / "spec" / "domain.json").read_bytes()).hexdigest()[:16]
        return data


def probe_env(config, env_id, out_dir):
    root = multistep_root(config)
    probe = Probe(root, env_id, config)
    flow_steps, seconds = probe.run()
    data = probe.report(flow_steps, seconds)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{env_id}.json").write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    return data


def main(argv=None):
    # the Mem0 env's worker imports a module named `main`: run from a directory that has none (not the repo root)
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--out", default=None)
    options = parser.parse_args(argv)
    config = load_config(options.config)
    out_dir = Path(options.out or Path(__file__).resolve().parents[1] / config["runs_dir"] / "probe")
    envs = list(config["envs"]) if options.all else options.env or []
    for env_id in envs:
        data = probe_env(config, env_id, out_dir)
        print(f"{env_id}: tools {data['tools_total']} eligible {data['eligible_candidates']} reachable {data['reachable_eligible']} "
              f"({data['reachability']:.0%}) writes {data['writes_reachable']}/{data['writes_eligible']} edges {len(data['edges'])} "
              f"drifting {data['drift']['drifting']} {data['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
