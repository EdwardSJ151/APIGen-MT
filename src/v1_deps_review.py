"""Cross-check the dependency graph against the env docs with the teacher, and keep only claims that quote the docs.

For every skeleton with two or more steps the teacher sees the docs of each tool in it and judges: does each setup step match a prerequisite the
docs state, does each linked argument carry the kind of entity the docs say that parameter takes, and what state does the setup create (one
sentence). A claim counts only if its quote is found verbatim in the docs that were shown. Everything it flags is for a person to read.

    python src/v1_deps_review.py --env a018_medusa --workers 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import v1_docs
    from .v1_construct import parse_json
    from .v1_envs import load_config, multistep_root
    from .v1_llm import Chat
else:
    import v1_docs
    from v1_construct import parse_json
    from v1_envs import load_config, multistep_root
    from v1_llm import Chat

REPO = Path(__file__).resolve().parents[1]
SYSTEM = ("You check a sequence of API calls against the product's documentation. Answer only from the documentation text you are given. "
          "Reply with one JSON object and nothing else.")


def provenance(steps, docs_of):
    lines = []
    for i, step in enumerate(steps, 1):
        notes = []

        def walk(node, name):
            if isinstance(node, dict):
                if "$ref" in node and set(node) <= {"$ref", "as", "before", "after"}:
                    head, _, ptr = node["$ref"].partition("#")
                    notes.append(f"{name} <- answer of step {head}, field {ptr.rsplit('/', 1)[-1]!r}" + (f" | docs say {name}: {docs_of(step['tool']).get(name, '(not documented)')}"))
                elif set(node) == {"$world", "default"}:
                    notes.append(f"{name} <- an existing {node['$world']} of the world")
                else:
                    for k, v in node.items():
                        walk(v, k)
            elif isinstance(node, list):
                for v in node:
                    walk(v, name)

        walk(step["args"], "arg")
        lines.append(f"step {i}: {step['tool']}" + ("".join(f"\n    {n}" for n in notes)))
    return "\n".join(lines)


def documented(root, env_id, template):
    """step number -> {top-level parameter: its description}: the only arguments the docs can judge (nested fields have no entry of their own)."""
    return {i: v1_docs.param_docs(v1_docs.tool_doc(root, env_id, s["tool"], 1800)) for i, s in enumerate(template, 1)}


def prompt(root, env_id, tool, template):
    names = [s["tool"] for s in template]
    sections = {n: v1_docs.tool_doc(root, env_id, n, 1800) for n in dict.fromkeys(names)}
    docs_of = lambda t: v1_docs.param_docs(sections.get(t, ""))  # noqa: E731
    shown = f"PRODUCT NOTES:\n{v1_docs.background(root, env_id, 3500)}\n\n" + "\n\n".join(f"DOCS OF {n}:\n{sections[n]}" for n in sections)
    body = f"""{shown}

SEQUENCE (it was run on the product and every call succeeded; the goal is the last step):
{provenance(template, docs_of)}

Judge it against the documentation above:
1. "prerequisites": for each earlier step, does the documentation say the next tool needs what it creates (an object, a state)? Give a quote.
2. "argument_kinds": for each argument taken from an earlier answer, is it the kind of value the documentation says that parameter takes? List any mismatch with a quote.
3. "state": one sentence describing what the earlier steps set up that the goal tool needs.
Reply as JSON: {{"prerequisites": [{{"step": 1, "documented": true, "quote": "exact words from the docs"}}], "argument_kinds": [{{"step": 2, "argument": "id", "matches": true, "quote": "exact words"}}], "state": "..."}}
Quotes must be copied exactly from the documentation above. If the documentation does not say, use "documented": false and an empty quote."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}], shown


def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def stems_of(text):
    """Lower-case word stems (a trailing s dropped) of the words with four or more letters."""
    return {w[:-1] if w.endswith("s") else w for w in re.findall(r"[a-z]{4,}", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text)).lower())} - {"result", "data", "item", "items"}


def source_words(template, step, argument):
    """Words naming where the argument's value comes from: the answer path it points into, or the kind of world entity it stands for."""
    found = []

    def walk(node, key):
        if isinstance(node, dict):
            if "$ref" in node and set(node) <= {"$ref", "as", "before", "after"} and key == argument:
                found.append(node["$ref"].partition("#")[2])
            elif set(node) == {"$world", "default"} and key == argument:
                found.append(node["$world"])
            else:
                for k, v in node.items():
                    walk(v, k)
        elif isinstance(node, list):
            for v in node:
                walk(v, key)

    if isinstance(step, int) and 1 <= step <= len(template):
        walk(template[step - 1]["args"], "")
    return stems_of(" ".join(found).replace("_", " "))


def consistent(template, params, item):
    """The value's source and the parameter's documented meaning share a word (variants/0/id and "the product variant"): not a defect."""
    description = params.get(item.get("step"), {}).get(item.get("argument"), "")
    return bool(source_words(template, item.get("step"), item.get("argument")) & stems_of(f"{item.get('argument')} {description}"))


def check(reply, shown, params, template):
    """Keep what quotes the docs; mark the rest. Returns the verified record and the problems found."""
    data = parse_json(reply.get("content"))
    haystack = norm(shown)
    problems, kept = [], {"prerequisites": [], "argument_kinds": [], "state": str(data.get("state", ""))[:300]}
    for key in ("prerequisites", "argument_kinds"):
        for item in data.get(key, []) if isinstance(data.get(key), list) else []:
            quote = norm(item.get("quote", ""))
            item["quote_verified"] = bool(quote) and quote in haystack
            kept[key].append(item)
            # A setup step the docs never mention is not an error: it ran, and the minimizer showed the goal fails without it. Only a
            # linked argument whose documented meaning disagrees with the value it carries is a defect to read.
            own = norm(params.get(item.get("step"), {}).get(item.get("argument"), ""))      # the quote must be that parameter's own description
            if key == "argument_kinds" and item.get("matches") is False and item["quote_verified"] and own and norm(item["quote"]) in own and not consistent(template, params, item):
                problems.append({"kind": key, **item})
    return kept, problems


def main(argv=None):
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", action="append", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--previous", help="a folder with deps/<env>.json and review/<env>.jsonl of an earlier run: a skeleton that has not changed keeps its earlier verdict")
    parser.add_argument("--config")
    options = parser.parse_args(argv)
    config = load_config(options.config)
    root = multistep_root(config)
    chat = Chat(config["teacher"]["base_url"], config["teacher"].get("model"))
    out_dir = REPO / config["runs_dir"] / "deps_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    for env_id in options.env:
        graph = json.loads((REPO / config["runs_dir"] / "deps" / f"{env_id}.json").read_text())
        todo = [n for n, t in sorted(graph["tools"].items()) if t["template"] and len(t["template"]) >= 2][: options.limit]

        kept_rows = {}
        if options.previous:
            before_graph, before_rows = Path(options.previous) / "deps" / f"{env_id}.json", Path(options.previous) / "review" / f"{env_id}.jsonl"
            if before_graph.exists() and before_rows.exists():
                old = json.loads(before_graph.read_text())["tools"]
                rows_before = {r["tool"]: r for r in map(json.loads, before_rows.read_text().splitlines()) if "error" not in r}
                kept_rows = {n: rows_before[n] for n in todo if n in rows_before and n in old and old[n]["template"] == graph["tools"][n]["template"]}

        def one(name):
            if name in kept_rows:
                return kept_rows[name]
            template = graph["tools"][name]["template"]
            messages, shown = prompt(root, env_id, name, template)
            try:
                kept, problems = check(chat(messages, max_tokens=3000, temperature=0.2, chat_template_kwargs={"enable_thinking": False}), shown, documented(root, env_id, template), template)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                return {"env": env_id, "tool": name, "error": f"{type(error).__name__}: {error}"[:160]}
            return {"env": env_id, "tool": name, "steps": [s["tool"] for s in template], **kept, "problems": problems}

        with ThreadPoolExecutor(max_workers=options.workers) as executor, (out_dir / f"{env_id}.jsonl").open("w") as handle:
            for record in executor.map(one, todo):
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        rows = [json.loads(line) for line in (out_dir / f"{env_id}.jsonl").read_text().splitlines()]
        flagged = [r for r in rows if r.get("problems") or r.get("error")]
        print(f"{env_id}: checked {len(rows)} ({len(kept_rows)} kept from the earlier run), flagged for review {len(flagged)}", flush=True)


if __name__ == "__main__":
    main()
