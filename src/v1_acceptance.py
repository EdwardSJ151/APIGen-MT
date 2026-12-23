"""Rollout and acceptance: the teacher solves a blueprint turn by turn and is scored only by programmatic checks.

Per turn: the model's state must equal the reference checkpoint, the reference results must show up in the model's results,
and a turn with no expected call must have no call. Call order is free. No judge decides correctness.
"""

from __future__ import annotations

import json
import re
import unicodedata

if __package__:
    from .v1_blueprints import apply_menu_delta, open_session, shown_menu
    from .v1_session import compare_rows, facts_missing, openai_tools
    from .v1_sft import tool_body
else:
    from v1_blueprints import apply_menu_delta, open_session, shown_menu
    from v1_session import compare_rows, facts_missing, openai_tools
    from v1_sft import tool_body

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. Use them when they are needed to do what the user asks. "
    "Before you call a tool, check that every required value was given by the user or found in an earlier result; if one is missing and no tool can find it, "
    "ask the user for it and call nothing yet; never fill it in with a guess or an example. If no available tool can do what was asked, say so right away and call nothing: "
    "do not look anything up first and do not call other tools to approximate it. "
    "Only state what you actually did or found in the tool results."
)
# How the assistant words its replies is not fixed: one style per blueprint, so the data does not collapse to one voice.
REPLY_STYLES = (
    "Keep replies short.",
    "Reply in a few plain sentences that say what you did and what came back.",
    "Give the relevant details from the results, as much as the user would want to see.",
    "Answer conversationally, in the user's own register.",
    "Reply with a short summary, and add a note when something in the results is worth the user's attention.",
)


def reply_style(bp):
    """A style chosen from the blueprint id, so the same blueprint always gets the same one."""
    return REPLY_STYLES[int(str(bp["id"])[:6], 16) % len(REPLY_STYLES)]


SINGLE_TURN_PROMPT = SYSTEM_PROMPT + " When a request needs several independent calls, make all of them together in a single reply."
STEP_LIMIT = 20
STALL_LIMIT = 3       # the same calls with the same results this many times in a row end the turn: the model is looping, and every further step is wasted


def norm_text(text):
    """Lower case, accents folded (Gdańsk = Gdansk), commas dropped, spaces collapsed."""
    folded = "".join(c for c in unicodedata.normalize("NFKD", str(text).lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[,]", "", folded)).strip()


def bare_url(text):
    return re.sub(r"https?://(www\.)?", "", str(text).lower()).rstrip("/")


def parse_arguments(raw):
    if isinstance(raw, dict):
        return raw, None
    try:
        value = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError) as error:
        return None, f"arguments are not valid JSON: {error}"
    return (value, None) if isinstance(value, dict) else (None, "arguments are not a JSON object")


def run_turn(chat, session, messages, turn_number, options, max_context_chars=None):
    """One user turn: model calls and tool results until the model answers in text. Returns (final text, steps, error).
    The turn stops, with the error `context_cap`, once the conversation holds more than `max_context_chars` characters."""
    final, repeats, previous = "", 0, None
    for step in range(1, STEP_LIMIT + 1):
        if max_context_chars and sum(len(m.get("content") or "") for m in messages) > max_context_chars:
            return final, step - 1, "context_cap"
        tools = openai_tools(list(session.menu.values()), session.visible)
        message = chat(messages, tools=tools, **options)
        entry = {"role": "assistant", "content": message.get("content") or ""}
        for key in ("reasoning_content", "reasoning"):
            if message.get(key):
                entry["reasoning_content"] = message[key]
                break
        calls = message.get("tool_calls") or []
        if calls:
            entry["tool_calls"] = [{"id": c.get("id") or f"call_{turn_number}_{step}_{i}", "type": "function",
                                    "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]
                                                 if isinstance(c["function"]["arguments"], str) else json.dumps(c["function"]["arguments"])}}
                                   for i, c in enumerate(calls)]
        messages.append(entry)
        if not calls:
            if "<tool_call>" in entry["content"] or "<function=" in entry["content"]:
                return entry["content"], step, "unparsed_tool_call"
            return entry["content"], step, None
        for call in entry["tool_calls"]:
            arguments, problem = parse_arguments(call["function"]["arguments"])
            if problem:
                result = {"ok": False, "error": {"type": "invalid_argument", "message": problem}}
                session.calls.append({"turn": turn_number, "tool": call["function"]["name"], "env_id": None, "class": None, "arguments": {}, "result": result, "unknown": True})
            else:
                result = session.execute(call["function"]["name"], arguments, turn=turn_number)
                if getattr(session, "no_snippet", False) and call["function"]["name"] == "search":
                    result = session.calls[-1]["result"] = without_snippets(result)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": tool_body(json.dumps(result, default=str))})
        batch = [(m["content"], c["function"]["name"], c["function"]["arguments"]) for c, m in zip(entry["tool_calls"], messages[-len(entry["tool_calls"]):])]
        repeats = repeats + 1 if batch == previous else 1
        previous = batch
        if repeats >= STALL_LIMIT:
            return final, step, "stalled"
    return final, STEP_LIMIT, "step_limit"


def rollout(chat, root, bp, options=None, system_prompt=SYSTEM_PROMPT, volatile_kinds=None, max_context_chars=None):
    """The teacher answers every turn of the blueprint on fresh envs. A turn marked `new_session` starts a new conversation over the same
    stored state (memory sessions). `system_prompt=None` gives the model no system message (RL rollouts, as in the benchmarks). Returns an episode with the messages of each session and the state after each turn."""
    options = options or {}
    volatile_kinds = volatile_kinds or {}
    if system_prompt is not None:
        system_prompt = f"{system_prompt} {reply_style(bp)}"
    if bp.get("system_prompt"):
        system_prompt = f"{system_prompt} {bp['system_prompt']}" if system_prompt is not None else bp["system_prompt"]
    session = open_session(root, bp)
    session.no_snippet = bool(bp.get("no_snippet"))
    sessions = []
    messages = None
    turns = []
    for number, turn in enumerate(bp["turns"], 1):
        apply_menu_delta(session, turn)
        if messages is None or turn.get("new_session"):
            messages = [{"role": "system", "content": system_prompt}] if system_prompt is not None else []
            sessions.append({"messages": messages, "turns": []})
        sessions[-1]["turns"].append(number)
        visible_before = sorted(session.visible)
        messages.append({"role": "user", "content": turn["user_text"]})
        text, steps, error = run_turn(chat, session, messages, number, options, max_context_chars)
        touched = bp["turns"][number - 1].get("checkpoint", {}).get("mode") == "touched"
        record = {"turn": number, "final_text": text, "steps": steps, "error": error, "rows": session.kinds(volatile_kinds) if touched else session.rows(),
                  "tools_visible": visible_before}
        if turn["expected_behavior"] == "store":
            blob = norm_text(session.memory_text())
            record["stored"] = {fact: norm_text(fact) in blob for fact in turn["must_store"]}
        turns.append(record)
        if error:
            break
    return {"blueprint_id": bp["id"], "sessions": sessions, "turns": turns, "calls": session.calls, "system_prompt": system_prompt}


def without_snippets(result):
    """A search answer as a no-snippet search shows it (BFCL's web_search_no_snippet): each hit's title and link only, no generated answer."""
    if not result.get("ok") or not isinstance(result.get("result"), dict):
        return result
    body = {**result["result"], "answer": None, "results": [{k: v for k, v in hit.items() if k in ("url", "title")} for hit in result["result"].get("results", [])]}
    return {**result, "result": body}


def score(bp, episode):
    """Verdict of an episode against its blueprint: {"ok": bool, "turns": [{"turn", "ok", "reasons"}]}."""
    verdicts = []
    for number, turn in enumerate(bp["turns"], 1):
        reasons = []
        if number > len(episode["turns"]):
            verdicts.append({"turn": number, "ok": False, "reasons": ["not reached"]})
            continue
        got = episode["turns"][number - 1]
        calls_here = [c for c in episode["calls"] if c["turn"] == number]
        if got["error"]:
            reasons.append(got["error"])
        crashed = sorted({c["tool"] for c in calls_here if isinstance(c["result"].get("error"), dict) and c["result"]["error"].get("type") == "internal_error"})
        if crashed:
            reasons.append(f"the env crashed in {crashed}")      # a bug of the env, not an answer of the product: never training data
        behavior = turn["expected_behavior"]
        if behavior in ("ask", "refuse_missing_tool", "answer_only") and calls_here:
            reasons.append(f"{len(calls_here)} call(s) on a {behavior} turn: {sorted({c['tool'] for c in calls_here})}")
        if behavior == "act":
            checkpoint = turn["checkpoint"]
            so_far = [c for c in episode["calls"] if c["turn"] <= number]
            write_tools = set(turn.get("write_tools", []))
            reasons += compare_rows(got["rows"], checkpoint["rows"], checkpoint["mode"], so_far, write_tools)
            reasons += [f"fact missing {m}" for m in facts_missing(calls_here, turn["expected_calls"])]
            restored = set((turn.get("menu_delta") or {}).get("restore") or [])
            if restored and not restored & {c["tool"] for c in calls_here}:
                reasons.append(f"the restored tool {sorted(restored)} was not used")      # a call that changes no state would pass the state check without being made
            expected_writes = {c["tool"] for c in turn["expected_calls"] if c.get("class") == "write" and not c.get("expect_error")}
            for tool in sorted(expected_writes & {c["tool"] for c in calls_here}):
                if not any(c["result"].get("ok") for c in calls_here if c["tool"] == tool):      # a write with no state effect (a missing share) fails unseen otherwise
                    reasons.append(f"every call of the expected write {tool} failed")
            failed = [c for c in calls_here if not c["result"].get("ok") and c.get("unknown")]
            if failed:
                reasons.append(f"unknown tool or bad arguments: {sorted({c['tool'] for c in failed})}")
        if behavior == "store":
            reasons += [f"not stored: {fact!r}" for fact, found in got.get("stored", {}).items() if not found]
        if behavior in ("answer_only", "recall", "research"):
            text = norm_text(got["final_text"])
            reasons += [f"answer lacks {fact!r}" for fact in turn.get("answer_facts", []) if norm_text(fact) not in text]
            if turn.get("answer_any") and not any(norm_text(a) in text for a in turn["answer_any"]):
                reasons.append(f"answer lacks any of {turn['answer_any'][:4]}")
        if behavior == "research":
            blob = " ".join(json.dumps(c["result"], default=str, ensure_ascii=False) for c in calls_here if c["result"].get("ok"))
            seen = norm_text(blob)
            reasons += [f"never retrieved {fact!r}" for fact in turn.get("answer_facts", []) if norm_text(fact) not in seen]
            page = (turn.get("evidence") or {}).get("answer_page")
            if page and bare_url(page) not in bare_url(blob):
                reasons.append("never retrieved the page that holds the answer")
            if len(calls_here) < turn.get("min_calls", 2):
                reasons.append(f"fewer than {turn.get('min_calls', 2)} lookups")
        if behavior in ("ask", "refuse_missing_tool", "answer_only", "recall", "research") and not got["final_text"].strip():
            reasons.append("no reply")
        verdicts.append({"turn": number, "ok": not reasons, "reasons": reasons[:8]})
    return {"ok": all(v["ok"] for v in verdicts), "turns": verdicts}


# ---- single-turn call matching (no execution, as in an AST check)

def canon(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if re.fullmatch(r"-?\d+(\.\d+)?", text):
            return float(text)
        return re.sub(r"[^\w]+", " ", text).strip()
    if isinstance(value, list):
        return [canon(v) for v in value]
    if isinstance(value, dict):
        return {k: canon(v) for k, v in sorted(value.items())}
    return value


def call_key(name, arguments):
    return json.dumps([name, canon(arguments)], sort_keys=True)


def rollout_calls(chat, root, bp, options=None, system_prompt=SINGLE_TURN_PROMPT):
    """One request, no execution: the calls the model proposes for the single turn."""
    system_prompt = f"{system_prompt} {reply_style(bp)}"
    menu = list(shown_menu(root, bp))
    turn = bp["turns"][0]
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": turn["user_text"]}]
    message = chat(messages, tools=openai_tools(menu), **(options or {}))
    entry = {"role": "assistant", "content": message.get("content") or ""}
    for key in ("reasoning_content", "reasoning"):
        if message.get(key):
            entry["reasoning_content"] = message[key]
            break
    proposed, problems = [], []
    for i, call in enumerate(message.get("tool_calls") or []):
        arguments, problem = parse_arguments(call["function"]["arguments"])
        problems += [problem] if problem else []
        proposed.append({"tool": call["function"]["name"], "arguments": arguments or {}})
        entry.setdefault("tool_calls", []).append({"id": call.get("id") or f"call_{i}", "type": "function", "function": {
            "name": call["function"]["name"], "arguments": call["function"]["arguments"] if isinstance(call["function"]["arguments"], str)
            else json.dumps(call["function"]["arguments"])}})
    messages.append(entry)
    return {"blueprint_id": bp["id"], "sessions": [{"messages": messages, "turns": [1]}], "proposed": proposed, "problems": problems, "system_prompt": system_prompt,
            "tools": [m["name"] for m in menu]}


def score_calls(bp, episode):
    turn = bp["turns"][0]
    reasons = list(episode["problems"])
    proposed = sorted(call_key(c["tool"], c["arguments"]) for c in episode["proposed"])
    if turn["expected_behavior"] == "act":
        wanted = sorted(call_key(c["tool"], c["resolved_args"]) for c in turn["expected_calls"])
        if proposed != wanted:
            reasons.append(f"calls differ: wanted {len(wanted)}, got {len(proposed)}")
    elif proposed:
        reasons.append(f"{len(proposed)} call(s) on a {turn['expected_behavior']} turn")
    elif not episode["sessions"][0]["messages"][-1]["content"].strip():
        reasons.append("no reply")
    return {"ok": not reasons, "turns": [{"turn": 1, "ok": not reasons, "reasons": reasons[:8]}]}
