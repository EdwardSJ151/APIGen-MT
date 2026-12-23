"""Env access for the v1 generation system: config, env loading, tool resolution and argument filling.

Stdlib only. The envs live in the multistep-tool repo and are imported from there; nothing here modifies them.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "v1.json"
REST_CALL = re.compile(r"rest_call\('[^']+', '([A-Z]+) ([^']+)'")


def is_read_only(tools):
    """A product with no write tool: its multi-turn episodes are lookups that feed each other, checked by the facts they must retrieve."""
    return not any(t["class"] == "write" for t in tools.values())


def load_config(path=None):
    return json.loads(Path(path or CONFIG_PATH).read_text())


def multistep_root(config):
    root = Path(os.environ.get("MULTISTEP_ROOT") or config["multistep_root"]).expanduser()   # MULTISTEP_ROOT: a clone elsewhere (the cluster jobs)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def snake(text):
    return re.sub(r"(?<!^)(?=[A-Z])", "_", text).lower()


def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def singular(text):
    text = norm(text)
    if text.endswith("ies"):
        return text[:-3] + "y"
    if text.endswith("s") and not text.endswith("ss") and len(text) > 3:
        return text[:-1]
    return text


@dataclass
class Tool:
    name: str
    cls: str
    description: str
    props: dict
    required: list
    method: str | None = None
    path: str | None = None
    tag: str | None = None
    deprecated: bool = False
    schema: dict = field(default_factory=dict)

    @property
    def resolved(self):
        return self.method is not None


def load_domain(root, env_id):
    return json.loads((Path(root) / "envs" / env_id / "spec" / "domain.json").read_text())


def _openapi_index(spec_dir):
    index = {}
    path = spec_dir / "openapi.json"
    if not path.exists():
        return index
    for template, item in json.loads(path.read_text()).get("paths", {}).items():
        for method, op in item.items():
            if isinstance(op, dict):
                index[(method.upper(), template)] = op
    return index


def resolve_tools(root, env_id, omit=()):
    """name -> Tool, with each tool's HTTP method, path template and tag when the env has them.
    `omit`: parameters the env fills in itself (a session's default token and region, per its run doc): they are never required of a call."""
    spec_dir = Path(root) / "envs" / env_id / "spec"
    domain = load_domain(root, env_id)
    openapi = _openapi_index(spec_dir)
    by_operation = {snake(op["operationId"]): key for key, op in openapi.items() if op.get("operationId")}
    by_path_name = {}
    for method, template in openapi:
        stem = "_".join(snake(part.strip("{}")).replace("-", "_") for part in template.strip("/").split("/"))
        by_path_name.setdefault(method.lower() + "_" + stem, (method, template))
    ops_file = {}
    if (spec_dir / "ops.json").exists():
        content = json.loads((spec_dir / "ops.json").read_text())
        # a list of rows that name their tool (Redis, Column), or {"ops": {tool name: row}} (bunq)
        rows = content if isinstance(content, list) else [{**row, "tool": name} for name, row in content.get("ops", {}).items()]
        for row in rows:
            if row.get("tool"):
                ops_file[row["tool"]] = row
    tools = {}
    declares_required = any((raw.get("parameters") or {}).get("required") for raw in domain["tools"])
    for raw in domain["tools"]:
        params = raw.get("parameters") or {}
        required = [n for n in params.get("required", []) if n not in omit]
        if not required and not declares_required:
            # a tool that declares nothing required but marks parameters as validated by the service needs those parameters (Redis commands)
            required = [name for name, spec in params.get("properties", {}).items() if isinstance(spec, dict) and spec.get("x-service-validated") and name not in omit]
        tool = Tool(raw["name"], raw["class"], raw.get("description", ""), params.get("properties", {}), required, schema=params)
        match = REST_CALL.search(json.dumps(raw.get("steps", "")))
        key = (match[1], match[2]) if match else by_operation.get(tool.name) or by_path_name.get(tool.name)
        if key:
            tool.method, tool.path = key
            op = openapi.get(key, {})
            tool.tag = (op.get("tags") or [None])[0]
            tool.deprecated = bool(op.get("deprecated"))
        elif tool.name in ops_file:
            row = ops_file[tool.name]
            tool.method = row.get("method") or "CMD"
            tool.path = row.get("path") or row.get("command")
            tool.tag = row.get("tag") or row.get("group")
            tool.deprecated = bool(row.get("deprecated_since"))
        tools[tool.name] = tool
    return tools


_FIXTURES = {}
_LOCK = threading.Lock()


class Checked:
    """An env whose answers are also judged by their body: some APIs (sms77) answer HTTP 200 with an error code or `success: false` inside, which the env hands back as ok.
    `body_errors` in the env's config is a regular expression for an error code (a string result, or the `success` member of a dict)."""

    def __init__(self, env, pattern):
        self._env, self._pattern = env, re.compile(pattern)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def clone(self):
        return Checked(self._env.clone(), self._pattern.pattern)

    def failed(self, payload):
        if isinstance(payload, dict) and "success" in payload:
            flag = payload["success"]
            return flag is False or (isinstance(flag, str) and bool(self._pattern.fullmatch(flag)))
        return isinstance(payload, str) and bool(self._pattern.fullmatch(payload))

    def execute(self, name, arguments):
        result = self._env.execute(name, arguments)
        if result.get("ok") and self.failed(result.get("result")):
            return {"ok": False, "error": {"type": "body_error", "message": json.dumps(result.get("result"), default=str)[:300]}}
        return result


def load_env(root, env_id, fixture="normal", seed=0):
    """Build the env on a fixture and reset it. Returns None when the env has no world of that name (never for `normal`); any other failure of the fixture
    raises, with the env's own message. Fixture data is built once per process (some take 20 s) and copied for each env."""
    domain = load_domain(root, env_id)
    module = importlib.import_module(f"envs.{env_id}.env")
    with _LOCK:
        if (env_id, fixture) not in _FIXTURES:
            try:
                _FIXTURES[(env_id, fixture)] = module.load_fixture(f"{fixture}.json")
            except Exception as error:
                no_world = (isinstance(error, FileNotFoundError) and os.path.basename(str(error.filename)) == f"{fixture}.json") or "unknown variant" in str(error)
                if fixture == "normal" or not no_world:      # a file the fixture itself needs (bunq's key) is a real failure, not a missing world
                    raise
                _FIXTURES[(env_id, fixture)] = None
        data = _FIXTURES[(env_id, fixture)]
    if data is None:
        return None
    env_class = getattr(module, domain["class_name"], None) or module.Env          # a few specs name a class their module only exports as Env
    env = env_class(copy.deepcopy(data))
    env.reset(seed, f"v1-{env_id}")
    pattern = load_config()["envs"].get(env_id, {}).get("body_errors")
    return Checked(env, pattern) if pattern else env


def minimal_value(schema, now="2026-11-18T09:00:00Z", name=""):
    """The smallest value that satisfies a JSON schema: required members only, first enum member, defaults."""
    if not isinstance(schema, dict):
        return "probe"
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    if schema.get("default") not in (None, ""):
        return schema["default"]
    if "example" in schema:
        return schema["example"]
    kind = schema.get("type")
    kind = kind[0] if isinstance(kind, list) else kind
    if kind == "string" and isinstance(schema.get("type"), list) and "number" in schema["type"]:
        kind = "number"
    if kind is None and "properties" in schema:
        kind = "object"
    if kind == "object":
        props = schema.get("properties", {})
        required = set(schema.get("required", [])) | set(schema.get("x-required", []))
        return {key: minimal_value(props.get(key, {}), now, key) for key in props if key in required}
    if kind == "array":
        items = schema.get("items", {})
        return [minimal_value(items, now, name)] if schema.get("minItems", 0) > 0 else []
    if kind in ("integer", "number"):
        low = schema.get("minimum")
        if low is None:
            hint = re.search(r"(\d+) to (\d+)", str(schema.get("description", "")))
            low = int(hint[1]) if hint else 1
        return int(low) if kind == "integer" else float(low)
    if kind == "boolean":
        return False
    fmt = schema.get("format", "")
    if fmt == "date":
        return now[:10]
    if fmt in ("date-time", "datetime"):
        return now
    if fmt == "email" or "email" in name.lower():
        return "probe@example.com"
    return "probe"


def snapshot_rows(snapshot):
    """(table, key) -> row for every keyed row of a snapshot; the meta block comes back under ('meta', name)."""
    rows = {}
    for table, value in snapshot.items():
        if isinstance(value, list):
            for row in value:
                if not isinstance(row, dict):
                    continue
                text = json.dumps(row, sort_keys=True, default=str)
                # a docs row has `k`; a plain table of records names a row by its id, else by its own content (a changed row then reads as removed and added)
                ident = row.get("k", row.get("id"))
                rows[(table, str(ident) if ident is not None else "#" + hashlib.sha256(text.encode()).hexdigest()[:16])] = text
        elif isinstance(value, dict):
            for name, item in value.items():
                rows[(table, str(name))] = json.dumps(item, sort_keys=True, default=str)
    return rows


def changed_rows(before, after):
    """The (table, key) pairs that differ between two snapshots; tuples (table, key, kind)."""
    first, second = snapshot_rows(before), snapshot_rows(after)
    out = []
    for key in sorted(set(first) | set(second)):
        if first.get(key) != second.get(key):
            out.append((*key, "added" if key not in first else "removed" if key not in second else "changed"))
    return out


# Tools that are access plumbing and not the product surface: matched on name, path and tag words. Versioned with the method.
PLUMBING = re.compile(
    r"(?<![a-z])(auth|oauth|authorize|login|logout|tokens?|api[_-]?keys?|apikey|passwords?|mfa|sessions?|captcha|webhooks?|"
    r"avatars?|icons?|theming|themes?|previews?|export|setup|wipe|client[_-]?flow|real[_-]?time|register[_-]?queue|"
    r"fetch[_-]?api[_-]?key|events?[_-]?queue|upload)(?![a-z])", re.I)


def is_plumbing(tool):
    return bool(PLUMBING.search(" ".join(filter(None, (tool.name, tool.path, tool.tag)))))


def worlds_of(root, env_id, include_skewed=False):
    """The worlds an env has locally: its fixtures plus the extra orgs, shops or agencies fetched from Hugging Face (`python -m envs.fetch <env>`)."""
    module = importlib.import_module(f"envs.{env_id}.recipe")
    return [v for v in module.VARIANTS if include_skewed or v != "skewed"]


IDEMPOTENCY = re.compile(r"idempot", re.I)
MADE_UNIQUE = re.compile(r"-c\d+$")      # a key `save_chain` already made unique: ids derived from it stay valid when the recipe is replayed


def unique_keys(args, token):
    """The call's arguments with an idempotency key made unique to this call: an API that honours idempotency answers a second call with the same key
    from the first one's cache, so a recorded chain that reuses one key would 'succeed' without doing anything. A key that already ends in `-c<N>`
    was made unique when the recipe was saved and is kept, so ids the env derives from it match the literals the recipe stored."""
    if not isinstance(args, dict):
        return args
    return {k: (f"{v}-{token}" if IDEMPOTENCY.search(k) and isinstance(v, (str, int)) and not MADE_UNIQUE.search(str(v)) else v) for k, v in args.items()}


def hidden_params(config, env_id):
    """Transport arguments the model never sees (`hidden` in the env's config): param -> None (the env supplies it) or a fixed value,
    or {"table", "index"} for the key of a row of the world's state (bunq's session token)."""
    return config["envs"].get(env_id, {}).get("hidden", {})


def menu_spec(spec, hidden):
    """A tool spec as the model sees it: hidden parameters removed from the properties and the required list."""
    if not hidden or not any(name in (spec.get("parameters") or {}).get("properties", {}) for name in hidden):
        return spec
    params = copy.deepcopy(spec["parameters"])
    for name in hidden:
        params["properties"].pop(name, None)
    params["required"] = [n for n in params.get("required", []) if n not in hidden]
    return {**spec, "parameters": params}


def fill_hidden(env, spec, args, hidden):
    """The arguments of a call with the hidden parameters the tool declares filled in, for execution."""
    declared = (spec.get("parameters") or {}).get("properties", {})
    out = dict(args)
    for name, how in hidden.items():
        if how is None or name not in declared or name in out:
            continue
        if isinstance(how, dict):
            rows = env.state_snapshot()[how["table"]]
            out[name] = rows[how.get("index", 0)]["k"]
        else:
            out[name] = how
    return out


def run_step(env, name, args):
    """Run one recipe step. A name ending in "?" is a poll: it runs and a refusal does not fail the recipe (Plaid answers PRODUCT_NOT_READY to the first reads of an asset report, as the real product does while it builds one)."""
    result = env.execute(name.rstrip("?"), args)
    return {"ok": True, "result": result.get("result")} if name.endswith("?") else result
