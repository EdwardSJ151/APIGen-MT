"""Web-search family: multi-hop questions over the Tavily env's page corpus, modelled on BFCL v4 web search.

A chain of at least three linked pages (longer ones drawn with falling odds) follows the links stored with the pages. The teacher writes a
lead sentence and one nested question whose answer is a short fact in the last page, reachable only through every page before it; the
question names no page after the first. A question the teacher answers without searching is rejected. Half the episodes see search hits
without snippets (titles and links only); half the system prompts ask for an {'answer', 'context'} final reply. A rollout counts only if the
final answer contains the fact, the fact was in something the model retrieved, and it made at least one lookup per hop.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import urllib.parse
from pathlib import Path

if __package__:
    from .v1_blueprints import new_blueprint
    from .v1_construct import parse_json, persona
else:
    from v1_blueprints import new_blueprint
    from v1_construct import parse_json, persona

SYSTEM = (
    "You write hard but fair multi-hop questions for a search assistant. Reply with one JSON object and nothing else."
)
SKIP_HOSTS = {"github.com", "arxiv.org"}
SKIP_HOST_WORDS = re.compile(r"dictionary|thesaurus|wiktionary|tutorial|stackoverflow|stackexchange", re.I)
SKIP_TITLE_WORDS = re.compile(r"tutorial|meaning|translation|how to|definition|cheat sheet|login", re.I)
EXCERPT = 1800
LABELS = ["A", *[f"P{i}" for i in range(2, 12)]]
PAGE_LABEL = re.compile(r"\b(page|document|source|passage|article)\s+([A-Z]|P?\d{1,2})\b|\[(A|P\d{1,2})\]", re.I)
MAX_HOPS = 8
FORMAT_NOTE = "For your final answer, reply in this format: {'answer': the short and precise answer, 'context': a brief explanation of how you found it}."
SEARCH_NOTES = (
    "Answer with the search tools: look the facts up and read the pages that hold them instead of answering from memory. Give the answer in one or two sentences.",
    "You have web search and page extraction. Use them to find each fact the question needs, open the page when the snippet is not enough, and then answer briefly.",
    "Do not answer from memory. Search, extract the pages you need, and answer briefly from what they say.",
)


def norm_url(url):
    p = urllib.parse.urlparse(str(url).strip())
    return (p.netloc.lower().removeprefix("www.") + p.path.rstrip("/") + (("?" + p.query) if p.query else "")).lower()


def norm_text(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.]", " ", str(text).lower())).strip()


class Corpus:
    def __init__(self, root):
        self.db = sqlite3.connect(f"file:{Path(root) / 'envs/web_corpus/data/corpus.sqlite'}?mode=ro", uri=True, check_same_thread=False)
        self.ids = {u: i for u, i in self.db.execute("select url_norm, id from pages")}
        self.graph = None
        self.lock = threading.Lock()

    def links(self):
        """page id -> ids of the corpus pages it links to (built once, under a lock, so threads never see a half-built graph)."""
        with self.lock:
            if self.graph is not None:
                return self.graph
            graph = {}
            for pid, host, links in self.db.execute("select id, host, links from pages where links is not null and links != ''"):
                if host in SKIP_HOSTS:
                    continue
                try:
                    found = json.loads(links)
                except json.JSONDecodeError:
                    continue
                targets = sorted({self.ids[n] for u in found if (n := norm_url(u if isinstance(u, str) else u.get("url", ""))) in self.ids} - {pid})
                if targets:
                    graph[pid] = targets
            self.graph = graph
        return self.graph

    def page(self, pid):
        with self.lock:
            row = self.db.execute("select id, url, host, title, text from pages where id = ?", (pid,)).fetchone()
        return {"id": row[0], "url": row[1], "host": row[2], "title": row[3], "text": row[4] or ""}

    def subject(self, page):
        return norm_text(re.split(r"\s[-|–:]\s", page["title"])[0])

    def chain(self, rng, hops=2, avoid=()):
        """A chain of linked pages; neither its first nor its last page is one of `avoid` (the start and answer pages of earlier questions)."""
        graph = self.links()
        starts = sorted(set(graph) - set(avoid))
        for _ in range(200):
            a = rng.choice(starts)
            path = [a]
            for _ in range(hops):
                options = [t for t in graph.get(path[-1], []) if t not in path and t in graph or (len(path) == hops and t not in path and t not in avoid)]
                if not options:
                    break
                path.append(rng.choice(options))
            if len(path) == hops + 1:
                pages = [self.page(p) for p in path]
                if any(SKIP_HOST_WORDS.search(p["host"] or "") or SKIP_TITLE_WORDS.search(p["title"] or "") for p in pages):
                    continue
                if all(len(p["text"]) >= 1500 and p["title"] for p in pages) and len({p["title"] for p in pages}) == hops + 1 \
                        and all(len(self.subject(b)) >= 4 and self.subject(b) in norm_text(a["text"]) for a, b in zip(pages, pages[1:])):
                    return pages
        return None


def question_prompt(pages, who):
    parts = []
    for label, page in zip(LABELS, pages):
        parts.append(f"[{label}] {page['title']} ({page['url']})\n{page['text'][:EXCERPT]}")
    final = LABELS[len(pages) - 1]
    body = f"""{chr(10).join(parts)}

The pages above are linked in order: each one links to the next. Write one hard question for a search assistant that has to follow the whole chain, in the style of a research benchmark:
- First a short lead sentence that sets the general topic and gives no hint of any entity in the chain.
- Then ONE nested question that starts from something [A] is about (name that) and reaches a fact in [{final}] only through every page in between: each step is described by what the previous page says about it ("the city where the studio that made X is based", "the river that flows through the capital of ...").
- The answer is a short exact string (a name, a year, a number, a place) that appears word for word in [{final}] and nowhere in the question.
- Never name the subject of any page after [A]; describe it through the page before it.
- Every link is a concrete fact the earlier page states ("the city where it was founded"), never a vague tie ("has connections to", "is related to").
- Do not add facts that pick out a later subject on their own (its location, size, a famous feature): someone who skips the earlier steps must not be able to find it.
- If a page states something that changes over time, pin it the way the page does ("according to <the source it cites>", "as of <year>").
- No mention of pages, labels, links, documents or sources by letter; it reads as a question a person would ask.
- "aliases": other ways of writing the same answer (a shorter form, a full name), only ones a reader would accept.
Reply as JSON: {{"question": "lead sentence + question", "answer": "exact string", "aliases": ["..."], "why": "one line: what each hop contributes"}}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def check(question, answer, pages):
    text_c = norm_text(pages[-1]["text"])
    needle = norm_text(answer)
    if not needle or len(needle) > 60:
        return "bad answer length"
    if needle not in text_c:
        return "answer not in the last page"
    if needle in norm_text(question):
        return "answer in the question"
    if PAGE_LABEL.search(question):
        return "the question names a page by its label"
    shared = [w for w in needle.split() if len(w) >= 5 and w in norm_text(question).split()]
    if shared:
        return f"question gives away {shared[0]!r}"
    if any(needle in norm_text(p["text"]) for p in pages[:-1]):
        return "answer also in an earlier page"
    low = norm_text(question)
    for page in pages[1:]:
        title = norm_text(re.split(r"\s[-|–]\s", page["title"])[0])
        if len(title) >= 4 and title in low:
            return f"question names {title!r}"
    return None


def shortcut(chat, question, text_options=None):
    """A reason to reject a chain question whose later subject is found without the earlier steps, or whose steps are tied by a vague link."""
    reply = chat([{"role": "user", "content": f"""A chain question must be solved step by step: each step names its subject only through the step before.

Question: {question}

Check two things.
1. shortcut: does the question describe any later subject (not the first one) with facts that identify it on their own, so a reader could find it without solving the earlier steps?
2. vague_link: is any step tied to the previous one only by a vague relation ("has connections to", "is related to", "is associated with") instead of a concrete fact?
Reply as JSON: {{"shortcut": true or false, "vague_link": true or false, "why": "one line"}}"""}], **(text_options or {}))
    try:
        data = parse_json(reply.get("content"))
    except (ValueError, TypeError, json.JSONDecodeError):
        return "chain check not valid"
    if data.get("shortcut") is True:
        return "a later step is found without the chain"
    if data.get("vague_link") is True:
        return "a step is tied by a vague link"
    return None


def construct_web(chat, root, config, corpus, rng, seed, text_options=None, tries=3, scope=None):
    """Returns (blueprint, None) or (None, reason)."""
    hops = 3
    while hops < MAX_HOPS and rng.random() < 0.5:       # at least three hops; each further hop with even odds, so long chains are rarer but present
        hops += 1
    pages = None
    for length in range(hops, 2, -1):                   # the corpus may hold no chain that long from a fresh start: take the longest it has
        pages = corpus.chain(rng, length, scope.covered() if scope else ())
        if pages:
            hops = length
            break
    if pages is None:
        return None, "no chain"
    if scope:
        scope.note(items={pages[0]["id"], pages[-1]["id"]})
    who = persona(rng)
    last = "no question"
    for _ in range(tries):
        reply = chat(question_prompt(pages, who), **(text_options or {}))
        try:
            data = parse_json(reply.get("content"))
            question, answer = data["question"].strip(), str(data["answer"]).strip()
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
            last = f"not valid: {error}"
            continue
        problem = check(question, answer, pages)
        if not problem:
            closed = chat([{"role": "user", "content": question + "\nAnswer in one short line from what you know; do not search."}], **(text_options or {}))
            if norm_text(answer) in norm_text(closed.get("content") or ""):
                problem = "answerable without searching"
        if not problem:
            problem = shortcut(chat, question, text_options)
        if problem:
            last = problem
            continue
        aliases = [str(a).strip() for a in data.get("aliases") or [] if str(a).strip() and norm_text(a) != norm_text(answer)][:4]
        extra = ["crawl", "map"] if rng.random() < 0.3 else []
        menu = [{"env_id": "a005_tavily", "tool": t} for t in ("search", "extract", *extra)]
        turn = {"user_text": question, "expected_behavior": "research", "expected_calls": [], "answer_facts": [answer], "aliases": aliases, "min_calls": hops,
                "evidence": {"answer_page": pages[-1]["url"], "pages": [p["url"] for p in pages], "why": data.get("why", "")}}
        envs = [{"env_id": "a005_tavily", "fixture": "normal", "seed": 0, "conglomerate_id": "a005_tavily:web"}]
        bp = new_blueprint("web_search", envs, who, "web", menu, [turn], config["method_version"], variant_kind=f"{hops}_hop",
                           provenance={"seed": seed, "hops": hops})
        bp["no_snippet"] = rng.random() < 0.5             # search hits with titles and links only, as in BFCL's no-snippet category
        bp["system_prompt"] = rng.choice(SEARCH_NOTES) + (" " + FORMAT_NOTE if rng.random() < 0.5 else "")
        return bp, None
    return None, f"question_failed: {last}"
