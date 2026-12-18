"""Web-search family: multi-hop questions over the Tavily env's page corpus.

A chain of pages A -> B -> C follows the links stored with the pages. The teacher writes a question whose answer is a short fact in C
that can only be reached through B, which A leads to. The question names neither B nor C. A rollout counts only if the final answer
contains the fact and the fact was in something the model retrieved.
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
        """A chain of linked pages; its first page is never one of `avoid` (the start pages of earlier questions)."""
        graph = self.links()
        starts = sorted(set(graph) - set(avoid))
        for _ in range(200):
            a = rng.choice(starts)
            path = [a]
            for _ in range(hops):
                options = [t for t in graph.get(path[-1], []) if t not in path and t in graph or (len(path) == hops and t not in path)]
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
    for label, page in zip("ABCDE", pages):
        parts.append(f"Page {label}: {page['title']} ({page['url']})\n{page['text'][:EXCERPT]}")
    final = "ABCDE"[len(pages) - 1]
    body = f"""{chr(10).join(parts)}

The pages are linked in order: each one links to the next. Write one question for a search assistant that has to follow that chain:
- It starts from something Page A is about (name that), and goes through what Page A says about the subject of Page B, to a fact in Page {final}.
- The answer is a short exact string (a name, a year, a number, a place) that appears word for word in Page {final} and nowhere in the question.
- The question must NOT name the subject of the middle page(s) or of Page {final}; it describes them through what the previous page says.
- It reads as a natural question a person would ask. No mention of pages, links or sources.
Reply as JSON: {{"question": "...", "answer": "exact string", "why": "one line: what each hop contributes"}}"""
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


def construct_web(chat, root, config, corpus, rng, seed, text_options=None, tries=3, scope=None):
    """Returns (blueprint, None) or (None, reason)."""
    hops = rng.choice((2, 2, 3))
    pages = corpus.chain(rng, hops, scope.covered() if scope else ())
    if pages is None:
        return None, "no chain"
    if scope:
        scope.note(items={pages[0]["id"]})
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
        if problem:
            last = problem
            continue
        extra = ["crawl", "map"] if rng.random() < 0.3 else []
        menu = [{"env_id": "a005_tavily", "tool": t} for t in ("search", "extract", *extra)]
        turn = {"user_text": question, "expected_behavior": "research", "expected_calls": [], "answer_facts": [answer],
                "evidence": {"answer_page": pages[-1]["url"], "pages": [p["url"] for p in pages], "why": data.get("why", "")}}
        envs = [{"env_id": "a005_tavily", "fixture": "normal", "seed": 0, "conglomerate_id": "a005_tavily:web"}]
        bp = new_blueprint("web_search", envs, who, "web", menu, [turn], config["method_version"], variant_kind=f"{hops}_hop",
                           provenance={"seed": seed, "hops": hops})
        bp["system_prompt"] = rng.choice(SEARCH_NOTES)
        return bp, None
    return None, f"question_failed: {last}"
