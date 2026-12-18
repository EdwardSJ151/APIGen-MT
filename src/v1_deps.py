"""The dependency graph of an env, built from what was verified by execution (the probe, the repair) and nothing guessed from names.

Per reachable tool the graph holds:
  requires    the entity kinds its parameters need, and which tools were seen to produce them
  produces    the entity kinds its answers carry
  template    a skeleton: the calls that reach the tool (its recipe) and the tool itself, each argument with its provenance:
                {"$ref": "N#/result/..."}   taken from the answer of step N
                {"$world": kind, "default": v}   an entity of the world (any world of the env can supply one of that kind)
                a literal                   free content (titles, quantities, text)
  depth       the number of steps of the template
A skeleton for a task is the merge of the templates of its goal tools. The structure is programmatic and reproducible; a model only fills
the free literals and writes the user's turns, and the execution of the instantiated skeleton is the check.

    python src/v1_deps.py build --all
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
from collections import defaultdict
from pathlib import Path

if __package__:
    from .v1_blueprints import at_path, resolve_refs
    from .v1_envs import IDEMPOTENCY, changed_rows, load_config, run_step, load_env, multistep_root, unique_keys
    from .v1_probe import stems
else:
    from v1_blueprints import at_path, resolve_refs
    from v1_envs import IDEMPOTENCY, changed_rows, load_config, run_step, load_env, multistep_root, unique_keys
    from v1_probe import stems

REPO = Path(__file__).resolve().parents[1]
GENERIC = {"true", "false", "none", "null", "default", "all", "asc", "desc"}
DEPS_VERSION = "d4"        # d2: a world id is a placeholder of the kind its argument names (other kinds may hold the same id); plain tables count as entities; a small id links to the answer field that fits the argument best (a field naming another thing never fits), not the first field holding the same number   # d4: a value an earlier answer produced that sits inside a longer text (a header `shared_link=<url>`) is linked with before/after text


def is_ref(node):
    return isinstance(node, dict) and "$ref" in node and set(node) <= {"$ref", "as", "before", "after"}


def idlike(key):
    key = str(key).lower()
    return key in ("id", "key", "uuid") or key.endswith(("id", "_id", "ids"))


def leaves(node, path="", key=""):
    """(pointer, value) of the scalars of an answer; short values only when their field is an id, so a count of 3 is not taken for entity 3."""
    if isinstance(node, dict):
        for k, value in node.items():
            if str(k).isdigit():                              # a key that is itself an id (per-user maps): the pointer would break in another world
                continue
            yield from leaves(value, f"{path}/{str(k).replace('~', '~0').replace('/', '~1')}", k)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from leaves(value, f"{path}/{i}", key)
    elif isinstance(node, (str, int)) and not isinstance(node, bool) and (len(str(node)) >= 4 or idlike(key)):
        yield path, node, str(key)


GENERIC_WORDS = {"id", "ids", "or", "result", "data", "create", "update", "get", "list", "delete", "post", "put", "patch", "set", "add", "remove", "the", "by", "from", "for", "response", "items", "records", "entries", "body", "payload"}


def words_of(text):
    """Word stems of a name or pointer in camelCase, snake_case or a path: `issueIdOrKey` -> issue, key. A trailing s is dropped, digits are ignored."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z]{3,}", text.lower())} - GENERIC_WORDS


SAME_THING = ({"bot", "user"}, {"channel", "stream"})   # a bot is a user (its id is the user id); Zulip calls its channels streams in the API


def same_thing(a, b):
    """Two word sets name the same thing: a shared word, one contains the other (`group` and `usergroup`; words of four letters or more), or the words are synonyms."""
    return any(x == y or (len(x) >= 4 and len(y) >= 4 and (x in y or y in x)) or any(x in g and y in g for g in SAME_THING) for x in a for y in b)


def distinctive(value):
    """A value two unrelated fields would not share by chance: `order_01PJTZ5AJ0`, not 10001 or `user`."""
    text = str(value)
    return len(text) >= 8 and any(c.isdigit() for c in text) and any(c.isalpha() for c in text)


def fit(path, tool, pointer, producer):
    """How many of an argument's words (its enclosing names `path`, in tool `tool`) the value found at `pointer` in the answer of `producer`
    also names. A bare `id` takes the kind its tool and the enclosing object are about. An answer field that names another thing than the
    argument (`priority_id` for an attachment id) fits nothing, whatever the producer's name shares with the tool."""
    own = words_of(path[-1]) if path else set()
    mine = own or words_of(" ".join(path[:-1])) | words_of(tool)
    segments = [seg for seg in pointer.split("/") if seg and not seg.isdigit()]
    field = segments[-1] if segments else ""
    if words_of(field) and not same_thing(mine, words_of(field)):
        return 0
    if not words_of(field) and len(segments) > 1 and words_of(segments[-2]) and not same_thing(mine, words_of(segments[-2])):
        return 0                                                    # `/result/parent/id` is the id of the parent, not of the result
    theirs = words_of(pointer.replace("/", " ")) | words_of(producer)
    return sum(1 for x in mine if same_thing({x}, theirs))


def supports_reference(path, tool, pointer, producer):
    """Whether the argument can take the value found at `pointer` in the answer of `producer`."""
    return fit(path, tool, pointer, producer) > 0


def key_stem(key):
    """`user_id` -> user; a bare `id` -> empty."""
    return "".join(c for c in str(key).lower() if c.isalpha()).removesuffix("ids").removesuffix("id")


def agrees(key, kind, tool):
    """Whether an argument named `key` can hold an entity of `kind`: `user_id` takes a user, not a message whose id happens to be the same number.
    A bare `id` takes the kind the tool is about (`get_orders_id` takes an order)."""
    stem = key_stem(key)
    core = re.sub(r"^[a-z]+\d+", "", kind) or kind                 # `tmf620importjob` is an importjob; the tool name has no API number
    if not stem:
        letters = "".join(c for c in tool.lower() if c.isalpha())
        return kind in letters or core in letters
    return stem in kind or kind in stem or stem in core or core in stem


def entities_of(env, rules=None):
    """kind -> the ids of that kind in a world, read from its state, not from a sample: `docs` rows keyed `kind/id`, rows keyed by a bare id in a
    table named after the kind, and plain tables of records with an `id` (sms77's groups and hooks)."""
    out = defaultdict(list)
    for table, rows in env.state_snapshot().items():
        if not isinstance(rows, list) or table in ("meta", "cases", "catalog", "account"):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            key = str(row["k"]) if "k" in row else None
            if table == "docs" and key and "/" in key:
                kind, ident = key.split("/", 1)
                out[singular_kind(kind.split("/")[0])].append(ident)
            elif table != "docs" and key and "/" not in key:
                out[singular_kind(table)].append(key)
            elif table != "docs" and key is None and row.get("id") not in (None, ""):
                out[singular_kind(table)].append(str(row["id"]))
    for kind, rule in (rules or {}).items():            # an env's row names are not always the ids its API takes (Redis `0/cfg:flags` is the key `cfg:flags` of database 0)
        keep = [i for i in out.get(kind, []) if re.search(rule["keep"], i)]
        out[kind] = [re.sub(rule["strip"], "", i) for i in keep]
    return dict(out)


def singular_kind(text):
    text = "".join(c for c in text.lower() if c.isalnum())
    return text[:-1] if text.endswith("s") and not text.endswith("ss") and len(text) > 3 else text


def world_values(entities):
    """str(id) -> every kind of the world that holds that id. Small ids repeat across kinds (ticket 1, locale 1, role 1): the argument's own
    name picks the kind (see `world_kind`), so a value is never tied to whichever kind sorts first."""
    out = defaultdict(list)
    for kind in sorted(entities):
        for ident in entities[kind]:
            if str(ident).lower() not in GENERIC and kind not in out[str(ident)]:
                out[str(ident)].append(kind)
    return dict(out)


def world_kind(known, text, key, tool):
    """The kind of world entity the argument `key` of `tool` names, when the value `text` is an id of that kind in the world."""
    if re.match(r"\d{4}-\d{2}-\d{2}", text):
        return None                                           # a date or timestamp is a value, not an entity (start and end would become the same instant)
    fits = [kind for kind in known.get(text, ()) if agrees(key, kind, tool)]
    fits = [kind for kind in fits if kind == key_stem(key)] or fits    # `filter_id` takes a filter, not the longer filterkeyword
    if not fits and key_stem(key) and len(text) >= 10 and len(known.get(text, ())) == 1:
        return known[text][0]                    # a long id that only one kind of entity holds is that entity, whatever the API calls it (a `deviceId` that is a SIM)
    return max(fits, key=len) if fits else None          # else the most specific kind: `get_ticket_priority` takes a ticketpriority, not a ticket


def answer_empty(result):
    """The answer holds nothing: null, an empty list or object, 0, or only such values."""
    if result is None or result in ("", [], {}, 0, "none") or result is False:
        return True
    if isinstance(result, list):
        return all(answer_empty(v) for v in result)
    if isinstance(result, dict):
        return all(answer_empty(v) for k, v in result.items() if k not in ("object", "has_more", "next_page", "total_count", "count", "total", "cursor", "next_cursor"))
    return False


def run_skeleton(root, config, env_id, steps, base=None, diff=True):
    """Run a skeleton on a fresh env from its own references. Returns (ok, rows the last step changed, the last answer). `diff=False` skips the two
    snapshots of the world that count the changed rows (on a large world they cost more than the run): used when the goal is known to write nothing."""
    env = base.clone() if base is not None else fresh_world(root, config, env_id)
    observed = []
    for i, step in enumerate(steps):
        try:
            args = resolve_refs(use_defaults(step["args"]), observed)
        except (KeyError, IndexError, TypeError, ValueError):
            return False, 0, None
        before = env.state_snapshot() if diff and i == len(steps) - 1 else None
        result = run_step(env, step["tool"], args)
        if not result.get("ok"):
            return False, 0, None
        observed.append(result)
    changed = len([c for c in changed_rows(before, env.state_snapshot()) if c[0] != "meta"]) if diff else 0
    return True, changed, observed[-1].get("result")


def execute_steps(root, config, env_id, steps, base=None):
    """Run a skeleton on a fresh env from its own references. Returns (ok, rows the last step changed)."""
    ok, changed, _ = run_skeleton(root, config, env_id, steps, base)
    return ok, changed


def refs_to(node, n):
    if isinstance(node, dict):
        if is_ref(node):
            return int(node["$ref"].partition("#")[0]) == n
        return any(refs_to(v, n) for v in node.values())
    if isinstance(node, list):
        return any(refs_to(v, n) for v in node)
    return False


def shift_refs(node, after):
    """Reference numbers above `after` go down by one (a step before them was dropped)."""
    if isinstance(node, dict):
        if is_ref(node):
            head, _, ptr = node["$ref"].partition("#")
            return {**node, "$ref": f"{int(head) - (int(head) > after)}#{ptr}"}
        return {k: shift_refs(v, after) for k, v in node.items()}
    if isinstance(node, list):
        return [shift_refs(v, after) for v in node]
    return node


def drop_step(steps, i):
    """The skeleton without step i (0-based), or None when a later step reads its answer."""
    if any(refs_to(s["args"], i + 1) for s in steps[i + 1:]):
        return None
    return [*steps[:i], *[{"tool": s["tool"], "args": shift_refs(s["args"], i + 1)} for s in steps[i + 1:]]]


def typed_key(node, key):
    """In `{"id": 7, "type": "user"}` the id is a user id: the argument is named after the sibling type."""
    kind = node.get("type")
    return f"{kind}_id" if key == "id" and isinstance(kind, str) and re.fullmatch(r"[a-z][a-z_]{2,30}", kind) else key


def given_values(node, key=""):
    """(name, value) of every scalar an earlier step was given as an argument."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from given_values(v, typed_key(node, k))
    elif isinstance(node, list):
        for v in node:
            yield from given_values(v, key)
    elif isinstance(node, (str, int)) and not isinstance(node, bool):
        yield key, node


_WORLDS = {}


def fresh_world(root, config, env_id):
    """A fresh world of the env, as `load_env` builds it. The first call loads it, the next ones clone that copy: on a large world a load costs several
    seconds and a clone a fraction of one, and a skeleton is replayed many times."""
    if env_id not in _WORLDS:
        _WORLDS[env_id] = load_env(root, env_id, "normal", config["probe"]["seed"])
    return _WORLDS[env_id].clone()


def build_template(root, config, env_id, chain, known):
    """chain: [[tool, args], ...] ending with the goal tool. Returns the minimal skeleton, or None if it does not run again from its own references."""
    env = fresh_world(root, config, env_id)
    results, steps = [], []
    given = {}                                                     # value -> the argument names it was first given under (not copied from an answer)
    for tool, args in chain:
        index = defaultdict(list)
        for j in range(1, len(results) + 1):                  # earliest answer first: the shortest dependency wins among holders that fit the argument
            for ptr, value, field in leaves(results[j - 1]):
                index[str(value)].append((j, ptr, field))


        def polymorphic(node, key):
            """`deletable_id: 1` next to `deletable_type: "Ticket"` is the id of a ticket: the sibling names the kind. `o_id` next to `object: "Ticket"` (Zammad's tags,
            links) is the id of that object: linked to the answer of the step that created one."""
            value, kind = node[key], node.get("type" if key == "id" else f"{key[:-3]}_type")
            if key == "o_id" and isinstance(node.get("object"), str) and isinstance(value, (str, int)) and not isinstance(value, bool) and str(value) not in given:
                word = singular_kind(node["object"]).lower()
                for j, ptr, field in index.get(str(value), []):
                    if word in chain[j - 1][0].lower() and field == "id":
                        ref = {"$ref": f"{j}#{ptr}"}
                        if type(at_path(results[j - 1], ptr)) is not type(value):
                            ref["as"] = "str" if isinstance(value, str) else "int"
                        return ref
            if (key == "id" or key.endswith("_id")) and isinstance(kind, str) and isinstance(value, (str, int)) and not isinstance(value, bool):
                kind = singular_kind(kind.split("::")[-1])
                if kind in known.get(str(value), ()):
                    return {"$world": kind, "default": value}
            return None

        def mark(node, path=()):
            key = path[-1] if path else ""
            if isinstance(node, dict):
                marked = {k: mark(v, (*path, typed_key(node, k))) for k, v in node.items()}
                return {k: (polymorphic(node, k) or m) if (m == node[k] or (isinstance(m, dict) and "$world" in m)) else m for k, m in marked.items()}    # a link to an earlier answer wins; a sibling that names the kind beats a world placeholder of another kind
            if isinstance(node, list):
                return [mark(v, path) for v in node]
            if isinstance(node, (str, int)) and not isinstance(node, bool):
                text = str(node)
                if len(path) == 1 and IDEMPOTENCY.search(key):          # each keyed call gets a key of its own (see unique_keys)
                    return f"idem-{len(steps) + 1}$run"
                if text in index and text not in given:                    # a value an earlier step was given is an input (its answer only echoes it), not something it produced
                    holders = sorted(index[text], key=lambda h: (h[0], any(seg.isdigit() for seg in h[1].split("/")), -fit(path, tool, h[1], chain[h[0] - 1][0]))) if distinctive(node) else sorted(index[text], key=lambda h: -fit(path, tool, h[1], chain[h[0] - 1][0]))   # a distinctive value: the earliest step, and in it a field without a list position, the one that fits the argument best (a transaction's `orderId` holds its own id too); ties keep the earliest
                    for j, ptr, field in holders:
                        stem = field.lower().replace("_", "").removesuffix("ids").removesuffix("id")
                        if (len(text) >= 4 or idlike(key) or (len(stem) >= 3 and stem in str(key).lower())) \
                                and (distinctive(node) or supports_reference(path, tool, ptr, chain[j - 1][0])):
                            ref = {"$ref": f"{j}#{ptr}"}
                            value = at_path(results[j - 1], ptr)
                            if type(value) is not type(node):
                                ref["as"] = "str" if isinstance(node, str) else "int"
                            return ref
                if isinstance(node, str):                              # a value an earlier answer produced, inside a longer text (a header `shared_link=<url>`)
                    inside = [v for v in index if len(v) >= 16 and v != text and v in text and v not in given and distinctive(v)] if text not in known else []   # a text that is itself a world value (a model handle `stub/text-embedding-3-small`) is a constant, not a link
                    if inside:
                        v = max(inside, key=len)
                        j, ptr, field = index[v][0]
                        before, _, after = text.partition(v)
                        return {"$ref": f"{j}#{ptr}", "before": before, "after": after}
                kind = world_kind(known, text, key, tool)
                if kind and (idlike(key) or (isinstance(node, str) and len(text) >= 6 and any(c.isdigit() for c in text))):
                    return {"$world": kind, "default": node}
            return node

        steps.append({"tool": tool, "args": mark(args)})
        for name, value in given_values(args):
            if str(value) not in index:                            # a value no earlier answer held was chosen by whoever wrote the call
                given.setdefault(str(value), set()).add(name)
        results.append(run_step(env, tool, unique_keys(copy.deepcopy(args), f"s{len(steps)}")))
    base = fresh_world(root, config, env_id)
    ok, wrote = execute_steps(root, config, env_id, steps, base)
    if not ok:
        return None
    return prune(root, config, env_id, steps, wrote, base)


def prune(root, config, env_id, steps, wrote, base):
    """Drop every step nothing needs; repeat, since a drop can free an earlier step. A step stays when dropping it would empty an answer that holds
    something: a read of a key nobody created also succeeds, but it reads nothing."""
    ok, _, last = run_skeleton(root, config, env_id, steps, base, diff=wrote > 0)
    full = ok and not answer_empty(last)
    dropped = True
    while dropped:
        dropped, i = False, 0
        while i < len(steps) - 1:
            trial = drop_step(steps, i)
            if trial is not None:
                ok, changed, last = run_skeleton(root, config, env_id, trial, base, diff=wrote > 0)
                if ok and (changed > 0) == (wrote > 0) and not (full and answer_empty(last)):
                    steps, dropped = trial, True
                    continue
            i += 1
    return steps


def refs_in(node):
    if isinstance(node, dict):
        if is_ref(node):
            head, _, ptr = node["$ref"].partition("#")
            return [(int(head), ptr)]
        return [r for v in node.values() for r in refs_in(v)]
    if isinstance(node, list):
        return [r for v in node for r in refs_in(v)]
    return []


def replace_ref(node, target, placeholder):
    if isinstance(node, dict):
        if is_ref(node):
            head, _, ptr = node["$ref"].partition("#")
            return placeholder if (int(head), ptr) == target else node
        return {k: replace_ref(v, target, placeholder) for k, v in node.items()}
    if isinstance(node, list):
        return [replace_ref(v, target, placeholder) for v in node]
    return node


def kind_of_pointer(ptr, kinds):
    """The entity kind a pointer into an answer names: /result/order/id -> order, /result/x/order_id -> order, /result/order_preview/id -> order."""
    parts = [p for p in ptr.split("/") if p]
    named = parts[-1][:-3] if parts and parts[-1].endswith("_id") else (parts[-2] if len(parts) >= 2 and parts[-1] == "id" else "")
    flat = "".join(c for c in named.lower() if c.isalpha())
    for kind in sorted(kinds, key=len, reverse=True):
        if len(kind) >= 3 and kind in flat:
            return kind
    return None


def with_world_entities(root, config, env_id, steps, entities, base, limit=24):
    """Where a later step reads an entity an earlier step created, try an entity of that kind the world already has (the worlds hold entities in
    many states); keep the swap only if the skeleton still runs and still changes state as before, then drop what became unnecessary."""
    ok, wrote, last = run_skeleton(root, config, env_id, steps, base)
    full = ok and not answer_empty(last)                       # a swap must not turn an answer that holds something into an empty one
    tried, changed = 0, True
    while changed and tried < limit:
        changed = False
        for target in sorted(set(refs_in([s["args"] for s in steps])), reverse=True):
            kind = kind_of_pointer(target[1], entities)
            if not kind:
                continue
            for ident in sorted(entities[kind])[:8]:
                tried += 1
                default = int(ident) if ident.isdigit() else ident
                trial = [{"tool": s["tool"], "args": replace_ref(s["args"], target, {"$world": kind, "default": default})} for s in steps]
                good, rows, answer = run_skeleton(root, config, env_id, trial, base, diff=wrote > 0)
                if good and (rows > 0) == (wrote > 0) and not (full and answer_empty(answer)):
                    pruned = prune(root, config, env_id, trial, wrote, base)
                    if len(pruned) < len(steps):
                        steps, changed = pruned, True
                        break
                if tried >= limit:
                    break
            if changed or tried >= limit:
                break
    return steps


def use_defaults(node, values=None):
    """The skeleton's arguments with every `$world` placeholder replaced by `values[kind]` or its default."""
    if isinstance(node, dict):
        if set(node) == {"$world", "default"}:
            value = (values or {}).get(node["$world"], node["default"])
            return int(value) if isinstance(node["default"], int) and isinstance(value, str) and value.isdigit() else value
        return {k: use_defaults(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [use_defaults(v, values) for v in node]
    return node


def fresh_names(node, suffix):
    """The recorded flows name what they create `Loc$run`; each instantiation gets its own suffix so two runs never collide."""
    if isinstance(node, str):
        return node.replace("$run", suffix)
    if isinstance(node, dict):
        return {k: fresh_names(v, suffix) for k, v in node.items()}
    if isinstance(node, list):
        return [fresh_names(v, suffix) for v in node]
    return node


def instantiate(steps, entities, rng):
    """Concrete steps for another world: each placeholder takes an entity of its kind from that world (the same one wherever the kind repeats)."""
    suffix = f"{rng.randrange(10 ** 5):05d}"
    chosen = {}
    for kind in sorted({k for s in steps for k in kinds_in(s["args"])}):
        if entities.get(kind):
            chosen[kind] = rng.choice(sorted(entities[kind], key=str))
    return [{"tool": s["tool"], "args": fresh_names(use_defaults(s["args"], chosen), suffix)} for s in steps]


def kinds_in(node):
    if isinstance(node, dict):
        if set(node) == {"$world", "default"}:
            return [node["$world"]]
        return [k for v in node.values() for k in kinds_in(v)]
    if isinstance(node, list):
        return [k for v in node for k in kinds_in(v)]
    return []


def merge(first, second):
    """The skeleton of two goals: the second one's steps that repeat the first one's opening steps are shared, the rest follow; references are remapped."""
    shared = 0
    while shared < min(len(first), len(second)) and first[shared] == second[shared]:
        shared += 1
    offset = len(first) - shared

    def remap(node):
        if isinstance(node, dict):
            if is_ref(node):
                head, _, ptr = node["$ref"].partition("#")
                n = int(head)
                return {**node, "$ref": f"{n if n <= shared else n + offset}#{ptr}"}
            return {k: remap(v) for k, v in node.items()}
        if isinstance(node, list):
            return [remap(v) for v in node]
        return node

    return [*first, *[{"tool": s["tool"], "args": remap(s["args"])} for s in second[shared:]]]


CONTENT_KEYS = {"name", "title", "description", "message", "text", "summary", "body", "note", "notes", "comment", "label", "subject", "content", "query", "keywords", "reason",
                "narrative", "caption", "bio", "first_name", "last_name", "display_name", "full_name", "email", "company_name", "topic", "headline", "details", "memo"}


def schema_at(schema, keys):
    """The schema of the value at a path of argument names (lists are walked through their items), or {}."""
    node = schema
    for key in keys:
        if not isinstance(node, dict):
            return {}
        if node.get("type") == "array" or isinstance(node.get("items"), dict):
            node = node.get("items") or {}
        node = (node.get("properties") or {}).get(key, {})
    return node if isinstance(node, dict) else {}


def declared_types(schema):
    """The types a schema allows, without null."""
    kinds = schema.get("type") if isinstance(schema, dict) else None
    return {k for k in (kinds if isinstance(kinds, list) else [kinds]) if k and k != "null"}


def coerce_scalar(value, types):
    """`value` as the one type the schema declares: "3001" for an integer parameter is 3001, 1.0 is 1, 3001 for a string parameter is "3001".
    A parameter that allows several types keeps the value it was recorded with."""
    if isinstance(value, bool):
        return value
    if types == {"integer"}:
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
    elif types == {"number"} and isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value):
        return float(value) if "." in value else int(value)
    elif types == {"string"} and isinstance(value, (int, float)):
        return str(value)
    return value


def named_kind(parent, tool, entities):
    """The world kind a parent key names (`productOrder` -> tmf622productorder), among kinds that start like the tool's API number when several fit."""
    words = re.findall(r"[A-Z]?[a-z]+", str(parent))
    full, last = "".join(words).lower(), (words[-1].lower() if words else "")
    if len(last) < 4:
        return None
    core = lambda k: re.sub(r"^[a-z]+\d+", "", k)                  # `tmf622productorder` -> productorder
    same = [k for k in entities if full and core(k) == full]
    exact = same or [k for k in entities if full and re.sub(r"\d", "", k).endswith(full)]
    found = exact or [k for k in entities if re.sub(r"\d", "", k).endswith(last)]
    if len(found) > 1:
        api = re.match(r"[a-z]+\d+", tool.lower())
        found = [k for k in found if api and k.startswith(api.group(0))] or found
    return found[0] if len(found) == 1 else None


def nested_id_spots(node, path=()):
    """(path of the parent keys, the value) of every `"id"` inside an argument: a literal or a `$world` placeholder, not a reference."""
    if isinstance(node, dict):
        for k, v in node.items():
            placeholder = isinstance(v, dict) and set(v) == {"$world", "default"}
            if k == "id" and path and (placeholder or (isinstance(v, (str, int)) and not isinstance(v, bool))):
                yield path, v
            elif isinstance(v, (dict, list)) and not is_ref(v) and not placeholder:
                yield from nested_id_spots(v, (*path, k))
    elif isinstance(node, list):
        for v in node:
            yield from nested_id_spots(v, path)


def retarget_nested_ids(root, config, env_id, steps, entities, base, limit=6):
    """A reference object `{"productOrder": {"id": X}}` takes the id of the kind its parent key names. The probe fills every `id` with the first
    entity of the world, an individual even where an order or a specification belongs; swap in an entity of the named kind, keeping the swap only
    if the skeleton still runs and still answers what it answered."""
    ok, wrote, last = run_skeleton(root, config, env_id, steps, base)
    if not ok:
        return steps
    full = not answer_empty(last)
    for i, step in enumerate(steps):
        for path, value in list(nested_id_spots(step["args"])):
            kind = named_kind(path[-1], step["tool"], entities)
            if not kind or kind == (value["$world"] if isinstance(value, dict) else None):
                continue
            for ident in sorted(entities[kind])[:limit]:
                swapped = copy.deepcopy(steps)
                node = swapped[i]["args"]
                for key in path:
                    node = node[key]
                    node = node[0] if isinstance(node, list) else node
                node["id"] = {"$world": kind, "default": int(ident) if ident.isdigit() else ident}
                good, rows, answer = run_skeleton(root, config, env_id, swapped, base, diff=wrote > 0)
                if good and (rows > 0) == (wrote > 0) and not (full and answer_empty(answer)):
                    steps = swapped
                    break
    return steps


def coerce_types(steps, specs):
    """The skeleton with every argument in the type its schema declares, so the reference calls it yields type-check."""
    def walk(node, schema):
        schema = schema if isinstance(schema, dict) else {}
        types = declared_types(schema)
        if isinstance(node, dict):
            if is_ref(node):
                return {**node, "as": "int" if types == {"integer"} else "str"} if types in ({"integer"}, {"string"}) else node
            if set(node) == {"$world", "default"}:
                return {**node, "default": coerce_scalar(node["default"], types)}
            return {k: walk(v, (schema.get("properties") or {}).get(k)) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v, schema.get("items")) for v in node]
        return coerce_scalar(node, types)

    return [{"tool": step["tool"], "args": {k: walk(v, (specs.get(step["tool"], {}).get("parameters", {}).get("properties") or {}).get(k))
                                            for k, v in step["args"].items()}} for step in steps]


def free_literals(steps, specs):
    """The literal strings of a skeleton a task may change: names, titles, messages, e-mail addresses and the like. A value with an enum or a format, a
    number, a flag or anything not named like content stays as recorded, because the env may need it exactly (`type=publishable`, `country_code=de`)."""
    free = []

    def walk(node, keys, step):
        if isinstance(node, dict):
            if is_ref(node) or set(node) == {"$world", "default"}:
                return
            for k, v in node.items():
                walk(v, [*keys, k], step)
        elif isinstance(node, list):
            for v in node:
                walk(v, keys, step)
        elif isinstance(node, str) and keys:
            leaf = schema_at(specs.get(step["tool"], {}).get("parameters", {}), keys)
            named = keys[-1].lower() in CONTENT_KEYS or keys[-1].lower().endswith(("_name", "_title", "_message", "_description"))
            if named and not leaf.get("enum") and not leaf.get("format") and not IDEMPOTENCY.search(keys[-1]):
                free.append({"step": steps.index(step) + 1, "path": ".".join(keys), "value": node.replace("$run", "")})

    for step in steps:
        walk(step["args"], [], step)
    return free


def typed(root, config, env_id, steps, specs, base):
    """The skeleton with schema-typed arguments, or the recorded one if the env no longer runs it that way."""
    coerced = coerce_types(steps, specs)
    if coerced == steps:
        return steps
    ok_before, wrote_before, _ = run_skeleton(root, config, env_id, steps, base)
    ok, wrote, _ = run_skeleton(root, config, env_id, coerced, base, diff=wrote_before > 0)
    return coerced if ok and (wrote > 0) == (wrote_before > 0) else steps


def build_env(config, root, env_id, probe, entities):
    known = world_values(entities)
    base = load_env(root, env_id, "normal", config["probe"]["seed"])
    specs = {s["name"]: s for s in base.tool_specs()}
    tools, kinds = {}, defaultdict(lambda: {"producers": set(), "consumers": set()})
    for edge in probe["edges"]:
        consumer = probe["tools"].get(edge["to"], {})
        if not consumer.get("params", {}).get(edge["param"], {}).get("id"):
            continue                                  # only id-typed parameters make an entity dependency
        for kind in edge.get("kinds", []):
            if edge["from"] != "seed" and edge["param"] != "(setup)":
                kinds[kind]["producers"].add(edge["from"])
                kinds[kind]["consumers"].add(f"{edge['to']}.{edge['param']}")
    for name, t in sorted(probe["tools"].items()):
        if not t["reachable"] or t["plumbing"] or t["deprecated"]:
            continue
        chain = [*(t["recipe"] or []), [name, t["args"] or {}]]
        template = build_template(root, config, env_id, chain, known)
        template = retarget_nested_ids(root, config, env_id, template, entities, base) if template else template
        template = typed(root, config, env_id, template, specs, base) if template else template
        short = with_world_entities(root, config, env_id, template, entities, base) if template and len(template) > 1 else template
        short = typed(root, config, env_id, short, specs, base) if short else short
        needs = [{"param": p, "kind": stems(p)[0] if stems(p) else p, "producers": sorted(kinds.get(stems(p)[0] if stems(p) else p, {"producers": ()})["producers"])[:6]}
                 for p in t["required"] if p in t["params"] and t["params"][p]["id"]]
        tools[name] = {"class": t["class"], "via": t["via"], "wrote": t.get("wrote"), "requires": needs,
                       "setup_tools": [step["tool"] for step in (template or [])[:-1]], "depth": len(template) if template else len(chain), "template": template,
                       "template_world": short if short != template else None, "depth_world": len(short) if short else None,
                       "free_literals": free_literals(short or template or [], specs)}
    return {"env": env_id, "method_version": config["method_version"], "deps_version": DEPS_VERSION, "domain_hash": probe["domain_hash"],
            "kinds": {k: {"producers": sorted(v["producers"]), "consumers": sorted(v["consumers"])[:40]} for k, v in sorted(kinds.items())},
            "tools": tools, "unbuilt": sorted(n for n, t in tools.items() if t["template"] is None)}


def sample(graph, rng, goals=1, min_depth=1, writes_only=False):
    """A skeleton for `goals` goal tools: merged templates of tools that have one, chosen at random (seeded)."""
    usable = sorted(n for n, t in graph["tools"].items() if t["template"] and t["depth"] >= min_depth and (t["class"] == "write" or not writes_only))
    if not usable:
        return None, []
    picked = [rng.choice(usable) for _ in range(goals)]
    steps = graph["tools"][picked[0]]["template"]
    for name in picked[1:]:
        steps = merge(steps, graph["tools"][name]["template"])
    return steps, picked


def main(argv=None):
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--env", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--from-artifacts", action="store_true", help="build from artifacts/v1/<env>/probe.json instead of the working folder runs/v1/probe")
    parser.add_argument("--config")
    options = parser.parse_args(argv)
    config = load_config(options.config)
    root = multistep_root(config)
    for env_id in list(config["envs"]) if options.all else options.env or []:
        path = REPO / "artifacts" / "v1" / env_id / "probe.json" if options.from_artifacts else REPO / config["runs_dir"] / "probe" / f"{env_id}.json"
        probe = json.loads(path.read_text())
        env = load_env(root, env_id, "normal", config["probe"]["seed"])
        graph = build_env(config, root, env_id, probe, entities_of(env, config["envs"][env_id].get("entity_ids")))
        out = REPO / config["runs_dir"] / "deps"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{env_id}.json").write_text(json.dumps(graph, indent=1, sort_keys=True, ensure_ascii=False))
        depth = [t["depth"] for t in graph["tools"].values()]
        print(f"{env_id}: {len(graph['tools'])} tools with a skeleton, {len(graph['unbuilt'])} not rebuilt; depth 1: {depth.count(1)}, 2: {depth.count(2)}, 3+: {len([d for d in depth if d >= 3])}", flush=True)


if __name__ == "__main__":
    main()


def describe_value(node):
    """An argument value as text for a reader: a reference names the step and the field it comes from, a placeholder names the kind of entity."""
    if isinstance(node, dict):
        if is_ref(node):
            head, _, ptr = node["$ref"].partition("#")
            field = "/".join(p for p in ptr.split("/") if p and p != "result" and not p.isdigit())
            core = f"<{field or 'result'} of step {head}>"
            return core if "before" not in node and "after" not in node else json.dumps(node.get("before", "")) + " + " + core + " + " + json.dumps(node.get("after", ""))
        if set(node) == {"$world", "default"}:
            return f"<an existing {node['$world']}>"
        return "{" + ", ".join(f"{k}: {describe_value(v)}" for k, v in node.items()) + "}"
    if isinstance(node, list):
        return "[" + ", ".join(describe_value(v) for v in node) + "]"
    if isinstance(node, str):
        return json.dumps(node.replace("$run", ""), ensure_ascii=False)
    return json.dumps(node)


def render(steps, descriptions=None, free=None):
    """A skeleton as numbered lines: the tool, what it does (its first description sentence), and its arguments with references spelled out.
    A value a task may change (`free`, from `free_literals`) is marked with a trailing `~`. This, not the raw JSON, is what a model reads."""
    changeable = {(f["step"], f["path"].split(".")[-1]) for f in (free or [])}
    lines = []
    for i, step in enumerate(steps, 1):
        about = (descriptions or {}).get(step["tool"], "")
        about = about.split(". ")[0].strip()[:110]
        args = ", ".join(f"{k}={describe_value(v)}{'~' if (i, k) in changeable else ''}" for k, v in step["args"].items())
        again = i > 1 and steps[i - 2]["tool"] == step["tool"] and steps[i - 2]["args"] == step["args"]
        note = "same call again: the env's state changes only after repeated reads" if again else about
        lines.append(f"{i}. {step['tool']}({args})" + (f"  # {note}" if note else ""))
    return "\n".join(lines)
