"""Decontamination against the benchmark test text, plus near-duplicate detection inside our own data.

The benchmark side is every BFCL v4 question file of the installed `bfcl_eval` package (single-turn, multi-turn, web search, memory and
the memory prerequisite conversations) and the tau2 task instructions. A message is flagged by the 13-gram and the edit-similarity
criteria of src/data/blueprints/decontam.py (loaded from the env repo, not copied).
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path


def load_module(root):
    path = Path(root) / "src/data/blueprints/decontam.py"
    spec = importlib.util.spec_from_file_location("v1_ext_decontam", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def strings_of(node, found):
    """Every user-facing question string in a BFCL record: `content` of messages and plain `question` strings."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "content" and isinstance(value, str):
                found.append(value)
            elif key in ("question", "user_question", "query") and isinstance(value, str):
                found.append(value)
            else:
                strings_of(value, found)
    elif isinstance(node, list):
        for item in node:
            strings_of(item, found)


def benchmark_texts(root, module):
    texts, sources = [], []
    data = next(Path(root).glob(".venv-bfcl/lib/python*/site-packages/bfcl_eval/data"), None)
    files = sorted(data.glob("BFCL_v4_*.json")) + sorted((data / "memory_prereq_conversation").glob("*.json")) if data else []
    for file in files:
        for line in file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            strings_of(record.get("question", record), texts)
        sources.append(file.name)
    more, loaded, missing = module.load_benchmark_texts()
    texts += more
    sources += [Path(p).name for p in loaded]
    texts = [t.strip() for t in texts if isinstance(t, str) and len(t.split()) >= 4]
    return texts, sources, missing


class Decontaminator:
    def __init__(self, root):
        self.module = load_module(root)
        self.texts, self.sources, self.missing = benchmark_texts(root, self.module)
        self.shingles = set()
        for text in self.texts:
            self.shingles |= self.module.word_shingles(text)
        self.strings = [self.module.normalize(t) for t in self.texts]
        self.words = [set(t.split()) for t in self.strings]
        self.index = {}
        for i, words in enumerate(self.words):
            for w in words:
                self.index.setdefault(w, []).append(i)

    def candidates(self, norm):
        """Benchmark strings that share enough words with the text for the edit-similarity criterion to be possible at all."""
        mine = set(norm.split())
        counts = {}
        for w in mine:
            for i in self.index.get(w, ()):
                counts[i] = counts.get(i, 0) + 1
        return [i for i, shared in counts.items() if shared / max(1, len(mine | self.words[i])) >= 0.4]

    def hit(self, text):
        if self.module.word_shingles(text) & self.shingles:
            return ("13gram", next(iter(self.module.word_shingles(text) & self.shingles)))
        norm = self.module.normalize(text)
        for i in self.candidates(norm):
            b = self.strings[i]
            if 0.5 * len(norm) <= len(b) <= 2.0 * len(norm) and self.module.indel_similarity(norm, b) >= self.module.INDEL_THRESHOLD:
                return ("indel", b)
        return None


class NearDuplicates:
    """Word 4-gram Jaccard over the user text of whole episodes; remembers what it has seen."""

    def __init__(self, threshold=0.7):
        self.threshold = threshold
        self.seen = []

    @staticmethod
    def shingles(text):
        words = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
        return {" ".join(words[i:i + 4]) for i in range(max(1, len(words) - 3))}

    def add(self, text, root=None):
        """True when the text is a near duplicate of one added before (it is not stored then). `root` is the id of the base blueprint a
        variant comes from: variants share their base's wording by design, so they are only compared with other families of blueprints."""
        grams = self.shingles(text)
        for other_root, other in self.seen:
            if (root is None or other_root != root) and len(grams & other) / max(1, len(grams | other)) >= self.threshold:
                return True
        self.seen.append((root, grams))
        return False
