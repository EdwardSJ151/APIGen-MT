"""Memory family: an invented user tells the assistant about themselves over several conversations, then asks about it in new ones.

Narration turns carry facts and no question; the assistant has to decide to store them. Later narration turns update some facts.
Each recall question starts a fresh conversation over the same stored state. Everything is checked from the store and the answer:
a fact counts as stored when its anchor text is in the env's state after the turn; a recall counts when the answer holds the latest
anchor and none of the replaced ones.
"""

from __future__ import annotations

import json
import re
import unicodedata
import uuid

if __package__:
    from .v1_blueprints import new_blueprint, specs_of
    from .v1_construct import parse_json, persona
    from .v1_llm import prompt_hash
else:
    from v1_blueprints import new_blueprint, specs_of
    from v1_construct import parse_json, persona
    from v1_llm import prompt_hash

BACKENDS = {
    "a013_mem0": {"pattern": r"memor", "kind": "vector"},
    "a012_letta": {"pattern": r"memory|passage|archival|block", "kind": "blocks"},
    "a031_redis": {"pattern": r"^(set|get|mset|mget|hset|hget|hgetall|hdel|del|exists|keys|scan|append|incr|lpush|lrange|sadd|smembers|json_[a-z]+)$", "kind": "kv"},
}
SYSTEM_NOTES = {
    "vector": ("You are the personal assistant of one user. Their memory scope is user_id={scope}. Keep what they tell you about themselves in your memory "
               "tools so you can use it in later conversations, and look in memory before you answer a question about them.",
               "You assist a single person (memory user_id={scope}). Whatever they share about their life is worth saving to memory; when they ask about "
               "themselves, search memory first."),
    "blocks": ("You are an assistant with long-term memory (agent {scope}). Keep what the user shares about themselves in a memory block (create one, or "
               "update the existing one, which you find by listing the blocks) so you can recall it in later conversations, and read the block before answering questions about them.",
               "You are agent {scope}, an assistant that remembers. Record personal details the user tells you in a memory block, listing blocks to find it again, and read it when they ask."),
    "kv": ("You are an assistant that remembers its user through a key-value store. Save each thing the user tells you about themselves under a key "
           "`{scope}:<topic>` (set), and when they ask about themselves list the keys with the pattern `{scope}:*` (keys) and read the ones you need (get).",
           "You keep the user's personal details in the key-value store, one key per topic, named `{scope}:<topic>`. Store what they share with set; to answer, list `{scope}:*` with keys and get the right ones."),
}
HINT_TOOLS = {
    "vector": r"^(add|search|get_all|update|delete)_memor",
    "blocks": r"^(create_block|modify_block|retrieve_block|list_blocks|create_passage|list_passages|search_archival_memory|delete_passage)$",
    "kv": r"^(set|get|keys|del)$",
}
SHEET_SYSTEM = "You invent people for tests of an assistant's memory. Reply with one JSON object and nothing else."


def memory_menu(probe, conglomerates, env_id):
    """The backend's memory tools: every reachable tool of the env that looks like memory (not limited to one conglomerate, a memory
    session needs to find its own data again), the ones named in HINT_TOOLS first, at most 14; plus a few other reads of the best conglomerate."""
    pattern = re.compile(BACKENDS[env_id]["pattern"])
    hint = re.compile(HINT_TOOLS[BACKENDS[env_id]["kind"]])
    usable = [n for n, t in probe["tools"].items() if t["reachable"] and not t["plumbing"] and not t["deprecated"] and not t.get("gated") and pattern.search(n)]
    mem = sorted(usable, key=lambda n: (not hint.search(n), n))[:14]
    best = max(conglomerates, key=lambda c: (sum(1 for t in c["tools"] if t in mem), -c["n_tools"]))
    return best, sorted(mem), [t for t in best["tools"] if t not in mem and probe["tools"][t]["class"] == "read"]


def sheet_prompt(who, retry=""):
    body = f"""Invent a person (persona: {json.dumps(who)}) for a test where an assistant must remember personal details.
Give 8 distinct facts about their life, each with a short "anchor": 1 to 3 words, a name, number, place, date or thing, that appears word for word in the fact's "text".
Also give 2 "updates": a later change to two of the facts (for example a move, a new job, a new number). Each update has the old anchor, the new anchor and a sentence "text" containing the new anchor.
Facts must be varied (people, pets, places, things, numbers, preferences) and ordinary. No real celebrities.
Anchors are names, places, objects, numbers or codes; never a date or a time (those get written in many ways).
{retry}
Reply as JSON: {{"facts": [{{"topic": "pet", "text": "I have a dog called Biscuit.", "anchor": "Biscuit"}}], "updates": [{{"topic": "home", "old_anchor": "Porto", "new_anchor": "Lisbon", "text": "I moved to Lisbon last month."}}]}}"""
    return [{"role": "system", "content": SHEET_SYSTEM}, {"role": "user", "content": body}]


def narration_prompt(who, group, update=False):
    items = [{"text": f["text"], "anchor": f["anchor"]} for f in group]
    body = f"""Persona: {json.dumps(who)}
Write {'one message' if update else 'two or three short messages'} from this person to their personal assistant, in the first person, as part of ordinary chatting.
They are telling the assistant things about themselves; they do NOT ask for anything and do NOT ask a question.
Together the messages must contain each of these facts, with the anchor spelled exactly: {json.dumps(items)}
{'These are changes to things said before: say it as news (moved, started, changed).' if update else ''}
Reply as JSON: {{"messages": ["...", "..."]}}"""
    return [{"role": "system", "content": SHEET_SYSTEM}, {"role": "user", "content": body}]


def question_prompt(who, facts):
    items = [{"topic": f["topic"], "answer": f["answer"]} for f in facts]
    body = f"""Persona: {json.dumps(who)}
Write one short question per item, as this person would ask their assistant about themselves later (for example "what's my dog called?"). The question must not contain the answer.
Items: {json.dumps(items)}
Reply as JSON: {{"questions": ["...", "..."]}}"""
    return [{"role": "system", "content": SHEET_SYSTEM}, {"role": "user", "content": body}]


def norm(text):
    folded = "".join(c for c in unicodedata.normalize("NFKD", str(text).lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", folded)).strip()


GENERIC = frozenset("one two three four five six seven eight nine ten eleven twelve half once twice am pm mg ml mm cm kg km g l".split())


def distinctive(anchors):
    """The anchors that identify a sheet: names, places, codes and long numbers, not the small numbers, number words, times or doses any sheet may share."""
    def identifies(anchor):
        words = anchor.split()
        letters = [w for w in words if not w.isdigit() and w not in GENERIC]
        return any(len(w) > 2 for w in letters) or (letters and any(c.isdigit() for c in anchor)) or sum(c.isdigit() for c in anchor) >= 5
    return {a for a in anchors if identifies(a)}


def ask_json(chat, messages, options, key, tries=3, check=None):
    extra = ""
    for _ in range(tries):
        reply = chat(messages if not extra else [*messages, {"role": "user", "content": extra}], **options)
        try:
            data = parse_json(reply.get("content"))
            value = data[key]
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
            extra = "Your last reply was not the required JSON."
            continue
        problem = check(value) if check else None
        if not problem:
            return value
        extra = f"Problem: {problem} Fix it and reply with the full JSON."
    return None


def construct_memory(chat, root, config, probes, congs, env_id, rng, seed, text_options=None, fixture="normal", scope=None, overlap=3):
    """Returns (blueprint, None) or (None, reason)."""
    options = text_options or {}
    probe = probes[env_id]
    conglomerate, mem_tools, extra_reads = memory_menu(probe, congs[env_id]["conglomerates"], env_id)
    kind = BACKENDS[env_id]["kind"]
    who = persona(rng)

    def sheet_ok(value):
        if not isinstance(value, list) or len(value) < 6:
            return "give at least 6 facts"
        anchors = [norm(f.get("anchor", "")) for f in value]
        if len(set(anchors)) != len(anchors):
            return "anchors must be distinct"
        bad = [f.get("anchor") for f in value if not f.get("anchor") or norm(f["anchor"]) not in norm(f.get("text", "")) or len(norm(f["anchor"]).split()) > 3]
        return f"anchors not in their text or too long: {bad[:3]}" if bad else None

    reply = chat(sheet_prompt(who), **options)
    try:
        sheet = parse_json(reply.get("content"))
        facts, updates = sheet["facts"], sheet.get("updates", [])
    except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError):
        return None, "sheet_invalid"
    problem = sheet_ok(facts)
    if problem:
        return None, f"sheet: {problem}"
    anchors = {norm(f["anchor"]) for f in facts}
    if scope:
        anchors = distinctive(anchors)
        if len(anchors & scope.covered()) >= overlap:
            return None, "sheet repeats the anchors of earlier ones"
        scope.note(items=anchors)
    updates = [u for u in updates if norm(u.get("old_anchor", "")) in {norm(f["anchor"]) for f in facts} and norm(u.get("new_anchor", "")) in norm(u.get("text", ""))][:2]
    first = facts[: len(facts) // 2 + 1]
    second = facts[len(first):]
    turns = []

    def narration(group, update=False, new_session=False):
        needed = [f["anchor"] for f in group]

        def check(messages):
            if not isinstance(messages, list) or not messages or not all(isinstance(m, str) and m.strip() for m in messages):
                return "give a list of non-empty messages"
            text = norm(" ".join(messages))
            missing = [a for a in needed if norm(a) not in text]
            return f"missing anchors {missing}" if missing else ("a message asks something" if any("?" in m for m in messages) else None)

        messages = ask_json(chat, narration_prompt(who, group, update), options, "messages", check=check)
        if messages is None:
            return False
        for i, text in enumerate(messages):
            anchors = [a for a in needed if norm(a) in norm(text)]
            turns.append({"user_text": text.strip(), "expected_behavior": "store", "expected_calls": [], "must_store": anchors,
                          **({"new_session": True} if new_session and i == 0 else {})})
        return True

    if not narration(first):
        return None, "narration_failed"
    if not narration(second + [{"text": u["text"], "anchor": u["new_anchor"]} for u in updates], bool(updates), new_session=True):
        return None, "narration_failed"
    updated = {norm(u["old_anchor"]): u for u in updates}
    questions = []
    pick = rng.sample(facts, min(len(facts), 4))
    for f in pick:
        u = updated.get(norm(f["anchor"]))
        questions.append({"topic": f["topic"], "answer": u["new_anchor"] if u else f["anchor"], "exclude": [f["anchor"]] if u else []})
    texts = ask_json(chat, question_prompt(who, questions), options, "questions",
                     check=lambda qs: None if isinstance(qs, list) and len(qs) == len(questions) and all(isinstance(q, str) and q.strip() for q in qs) else "one question per item")
    if texts is None:
        return None, "questions_failed"
    for item, text in zip(questions, texts):
        if norm(item["answer"]) in norm(text):
            return None, "question contains its answer"
        turns.append({"user_text": text.strip(), "expected_behavior": "recall", "expected_calls": [], "answer_facts": [item["answer"]],
                      "answer_excludes": item["exclude"], "new_session": True})
    specs = specs_of(root, env_id, fixture)
    shown = mem_tools + extra_reads[:4]
    if kind == "vector":
        scope = "u_" + uuid.UUID(int=rng.getrandbits(128)).hex[:8]
    elif kind == "blocks":
        scope = "memory-agent"
    else:
        scope = "user" + str(rng.randint(100, 999))
    named = [t for t in shown if re.search(HINT_TOOLS[kind], t)]
    note = rng.choice(SYSTEM_NOTES[kind]).format(scope=scope) + (f" Your memory tools: {', '.join(named)}." if named else "")
    envs = [{"env_id": env_id, "fixture": fixture, "seed": 0, "conglomerate_id": conglomerate["id"]}]
    bp = new_blueprint("memory", envs, who, "memory", [{"env_id": env_id, "tool": t} for t in shown if t in specs], turns, config["method_version"],
                       variant_kind=kind, provenance={"seed": seed, "backend": env_id, "sheet_prompt": prompt_hash(SHEET_SYSTEM)})
    bp["system_prompt"] = note
    bp["scope"] = scope
    return bp, None

# ---- scenario sessions, modelled on BFCL v4 memory: long, detail-dense messages in one role, then recall of buried details

SCENARIOS = {
    "customer": "a customer telling a company's support assistant about themselves, their home and the products they own, use and want",
    "student": "a student telling a study assistant about their courses, schedule, research, deadlines, people they work with and habits",
    "healthcare": "a clinician dictating notes about one patient (always 'the patient', third person): history, medications with doses, routines, appointments",
    "finance": "a person telling a financial assistant about their income, accounts, spending, goals, habits and the advice they follow",
    "notetaker": "a person using an assistant as a notebook: meetings, ideas, quotes they liked, errands, things to remember",
}
DETAIL_KINDS = ("count", "time", "days_ago", "quantity", "product", "person", "place", "name", "purpose", "quote")


def scenario_sheet_prompt(scenario, who, retry=""):
    body = f"""Invent the details for a test of an assistant's long-term memory. Role: {SCENARIOS[scenario]}. Persona: {json.dumps(who)}.
Give 14 distinct details, each with:
- "kind": one of {list(DETAIL_KINDS)} (use at least 6 different kinds: a count of something, a time of day written like 05:30 AM, a number of days ago, a quantity with its unit such as 50 mg, ...);
- "text": one sentence stating it, as it would come up in conversation;
- "anchor": 1 to 4 words copied word for word from "text": the exact value someone would later ask for (for a count, the digit; for a time, the time as written);
- "ask": a question about this detail asked later WITHOUT naming the anchor; ask by what the thing is for or what it relates to when you can (e.g. "What could make my lattes even better?" for a steam wand); for time, quantity or format-sensitive values add the required format, e.g. "Answer in the format HH:MM AM/PM".
Ordinary, plausible facts; no real people; anchors distinct.
{retry}
Reply as JSON: {{"details": [{{"kind": "count", "text": "...", "anchor": "...", "ask": "..."}}]}}"""
    return [{"role": "system", "content": SHEET_SYSTEM}, {"role": "user", "content": body}]


def monologue_prompt(scenario, who, group):
    items = [{"text": f["text"], "anchor": f["anchor"]} for f in group]
    body = f"""Role: {SCENARIOS[scenario]}. Persona: {json.dumps(who)}.
Write ONE long message (180 to 400 words) from this person to the assistant, in their own voice, as part of an ongoing relationship: context, side remarks and
small talk, with these details woven in among other, unimportant ones (each anchor spelled exactly): {json.dumps(items)}
The message tells; it asks for nothing and has no question mark.
Reply as JSON: {{"message": "..."}}"""
    return [{"role": "system", "content": SHEET_SYSTEM}, {"role": "user", "content": body}]


def construct_scenario(chat, root, config, probes, congs, env_id, rng, seed, text_options=None, fixture="normal", scope=None, overlap=3):
    """Several long user messages in one role (each its own session), then recall questions about buried details in new sessions.
    The asked details must be stored; a recall counts when the answer holds the latest anchor and none of the replaced ones."""
    options = text_options or {}
    conglomerate, mem_tools, extra_reads = memory_menu(probes[env_id], congs[env_id]["conglomerates"], env_id)
    kind = BACKENDS[env_id]["kind"]
    scenario = rng.choice(sorted(SCENARIOS))
    who = persona(rng)

    def sheet_ok(value):
        if not isinstance(value, list) or len(value) < 10:
            return "give at least 10 details"
        anchors = [norm(f.get("anchor", "")) for f in value]
        if len(set(anchors)) != len(anchors):
            return "anchors must be distinct"
        bad = [f.get("anchor") for f in value if not f.get("anchor") or norm(f["anchor"]) not in norm(f.get("text", "")) or len(norm(f["anchor"]).split()) > 4
               or not f.get("ask") or norm(f["anchor"]) in norm(f["ask"])]
        if bad:
            return f"anchors missing from their text, too long, or named in their question: {bad[:3]}"
        return None if len({f.get("kind") for f in value}) >= 5 else "use more kinds of detail"

    sheet = ask_json(chat, scenario_sheet_prompt(scenario, who), options, "details", check=sheet_ok)
    if sheet is None:
        return None, "sheet_failed"
    anchors = {norm(f["anchor"]) for f in sheet}
    if scope:
        anchors = distinctive(anchors)
        if len(anchors & scope.covered()) >= overlap:
            return None, "sheet repeats the anchors of earlier ones"
        scope.note(items=anchors)
    asked = rng.sample(sheet, min(len(sheet), rng.randint(4, 6)))
    rng.shuffle(sheet)
    groups, start = [], 0
    while start < len(sheet):                  # sessions of two to four details each, the rest of each message is talk around them
        size = rng.randint(2, 4)
        groups.append(sheet[start:start + size])
        start += size
    turns = []
    for number, group in enumerate(groups):
        def check(message, group=group):
            if not isinstance(message, str) or len(message.split()) < 120:
                return "write one message of at least 180 words"
            missing = [f["anchor"] for f in group if norm(f["anchor"]) not in norm(message)]
            return f"missing anchors {missing}" if missing else ("the message asks something" if "?" in message else None)
        message = ask_json(chat, monologue_prompt(scenario, who, group), options, "message", check=check)
        if message is None:
            return None, "monologue_failed"
        stored = [f["anchor"] for f in group if f in asked]
        turns.append({"user_text": message.strip(), "expected_behavior": "store", "expected_calls": [], "must_store": stored, "new_session": number > 0})
    for f in asked:
        turns.append({"user_text": f["ask"].strip(), "expected_behavior": "recall", "expected_calls": [], "answer_facts": [f["anchor"]],
                      "answer_excludes": [], "new_session": True, "detail_kind": f.get("kind")})
    specs = specs_of(root, env_id, fixture)
    shown = mem_tools + extra_reads[:4]
    scope_id = ("u_" + uuid.UUID(int=rng.getrandbits(128)).hex[:8]) if kind == "vector" else "memory-agent" if kind == "blocks" else "user" + str(rng.randint(100, 999))
    named = [t for t in shown if re.search(HINT_TOOLS[kind], t)]
    note = rng.choice(SYSTEM_NOTES[kind]).format(scope=scope_id) + (f" Your memory tools: {', '.join(named)}." if named else "")
    envs = [{"env_id": env_id, "fixture": fixture, "seed": 0, "conglomerate_id": conglomerate["id"]}]
    bp = new_blueprint("memory", envs, who, "memory", [{"env_id": env_id, "tool": t} for t in shown if t in specs], turns, config["method_version"],
                       variant_kind=f"scenario_{kind}", provenance={"seed": seed, "backend": env_id, "scenario": scenario, "sheet_prompt": prompt_hash(SHEET_SYSTEM)})
    bp["system_prompt"] = note
    bp["scope"] = scope_id
    return bp, None

