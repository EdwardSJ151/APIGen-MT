"""The env docs (docs/<env>/) as context for the repair agent and the planner: what the product does and how its state moves, a tool's own section
(route, full description, parameters, what it returns) and the shape of the objects it returns.

Read from the env repo; nothing is copied into this repo.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path


def docs_dir(root, env_id):
    return Path(root) / "docs" / env_id


@lru_cache(maxsize=None)
def read(path):
    path = Path(path)
    return path.read_text() if path.exists() else ""


def background(root, env_id, limit=6000):
    """Overview and implementation notes: what the env models, its states and rules. Cut at a paragraph boundary."""
    text = ""
    for name in ("overview.md", "implementation.md"):
        body = re.sub(r"^# .*\n", "", read(docs_dir(root, env_id) / name))
        text += body.strip() + "\n\n"
    if len(text) <= limit:
        return text.strip()
    cut = text[:limit].rsplit("\n\n", 1)[0]
    return cut.strip()


@lru_cache(maxsize=None)
def tool_sections(root, env_id):
    """tool name -> its section of the tools docs."""
    sections = {}
    folder = docs_dir(root, env_id) / "tools"
    files = sorted(folder.glob("*.md")) if folder.exists() else [docs_dir(root, env_id) / "tools.md"]
    for file in files:
        text = read(file)
        for match in re.finditer(r"^### `([^`]+)`.*?(?=^### `|\Z)", text, re.S | re.M):
            sections.setdefault(match[1], match[0].strip())
    return sections


def tool_doc(root, env_id, tool, limit=2200):
    section = tool_sections(str(root), env_id).get(tool, "")
    return section if len(section) <= limit else section[:limit] + "…"


@lru_cache(maxsize=None)
def object_lines(root, env_id):
    """object type -> its line of objects.md (member names and types)."""
    out = {}
    for line in read(docs_dir(root, env_id) / "objects.md").splitlines():
        match = re.match(r"- \*\*([^*]+)\*\*: (.*)", line)
        if match:
            out[match[1]] = match[2]
    return out


def returned_type(section):
    match = re.search(r"\*\*Returns\*\* `([^`]+)`", section or "")
    return match[1] if match else None


def object_doc(root, env_id, tool, limit=900):
    """The shape of what a tool returns, with the objects nested one level down."""
    kind = returned_type(tool_sections(str(root), env_id).get(tool, ""))
    lines = object_lines(str(root), env_id)
    if not kind or kind not in lines:
        return ""
    out = [f"{kind}: {lines[kind]}"]
    for nested in re.findall(r"\b([A-Z][A-Za-z0-9]+)\b", lines[kind]):
        if nested in lines and nested != kind and len(out) < 4:
            out.append(f"{nested}: {lines[nested]}")
    text = "\n".join(out)
    return text if len(text) <= limit else text[:limit] + "…"


def param_docs(section):
    """parameter name -> its description, from the parameter table of a tool section."""
    out = {}
    for line in (section or "").splitlines():
        match = re.match(r"\|\s*`([^`]+)`\s*\|[^|]*\|[^|]*\|\s*(.*?)\s*\|?\s*$", line)
        if match:
            out[match[1]] = match[2]
    return out
