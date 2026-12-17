"""Conglomerate builder: split an env's tools into coherent menus (at most 40 tools) from the probe output alone.

The method is fixed and versioned (docs/v1-methodology.md); the same probe output and config always give the same
conglomerates, byte for byte. There is no override file: when a result is wrong the global rule changes and the
method version is bumped.

    python src/v1_conglomerates.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .v1_envs import is_read_only, load_config, load_domain, multistep_root
    from .v1_probe import singular, stems
else:
    from v1_envs import is_read_only, load_config, load_domain, multistep_root
    from v1_probe import singular, stems

VERSION_SEGMENT = re.compile(r"v\d+\w*|api|rest|ocs|v2\.php|index\.php|remote\.php|cloud|apps|admin|store|\d+", re.I)
GENERIC_TAGS = {"undocumented", "default", "other", "misc", ""}
VERBS = {"get", "list", "create", "update", "delete", "set", "post", "put", "patch", "add", "remove", "fetch", "search", "find", "read", "write", "send",
         "cancel", "confirm", "accept", "reject", "start", "stop", "enable", "disable", "mark", "upload", "download", "check", "validate", "apply", "submit"}
LOOKUP_WORDS = {"all", "bulk", "details", "current", "my", "own", "me", "mine", "count", "validate", "internal"}
LABEL_STOP = {"and", "the", "for", "with", "api", "apis", "undocumented"}
CHAIN_DEPTH_LIMIT = 6
WORD = re.compile(r"[a-z]{3,}")
STOP_WORDS = {"the", "and", "for", "with", "that", "this", "from", "are", "can", "not", "all", "any", "its", "has", "have", "will", "when", "which", "into",
              "using", "use", "used", "returns", "return", "given", "specified", "specific", "optional", "required", "default", "request", "response", "api",
              "get", "list", "create", "update", "delete", "set", "post", "put", "patch", "add", "remove", "also", "such", "each", "one", "only", "calls"}
AFFINITY_COSINE = 0.6
BOILERPLATE_SHARE = 0.2


NSID = re.compile(r"[a-z][a-z0-9]*(\.[a-z][a-z0-9]*){2,}\.[A-Za-z][A-Za-z0-9]*")


def literal_segments(path, skip=0):
    """The topic-bearing segments of a path. A method named by a dotted namespace (`/xrpc/app.bsky.feed.getTimeline`) counts as its namespace
    (`app.bsky.feed`): the method name is the tool, not the topic."""
    if not path or "/" not in path:
        return []
    segments = [s for s in path.split("#")[0].strip("/").split("/") if s and not s.startswith("{") and not VERSION_SEGMENT.fullmatch(s)]
    return [s.rsplit(".", 1)[0] if NSID.fullmatch(s) else s for s in segments][skip:]


def constant_prefix(tools):
    """How many leading path segments are the same for most tools of the env (`rest/api/3` of Jira, `ocs/v2.php` of Nextcloud): they name the product, not a topic."""
    paths = [literal_segments(t.get("path")) for t in tools if t.get("path")]
    count = 0
    while paths and count < 3:
        values = Counter(p[count] for p in paths if len(p) > count)
        if not values or values.most_common(1)[0][1] < 0.9 * len(paths):
            break
        count += 1
    return count


def family(name):
    """The command family a tool name opens with (`bf_add` -> bf, `get_orders` -> orders): the first word that is not a verb."""
    parts = name.lower().split("_")
    return next((p for p in parts if p not in VERBS), parts[0])


def stem_word(word):
    for suffix in ("ing", "ion", "es", "e", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def unit_of(name, tool, skip=0):
    """Tag when the spec has a meaningful one, else the first literal path segment, else the name prefix."""
    tag = (tool.get("tag") or "").strip()
    if tag.lower() not in GENERIC_TAGS:
        return stem_word(re.sub(r"\s+", " ", tag.lower())) if " " not in tag else re.sub(r"\s+", " ", tag.lower())
    segments = literal_segments(tool.get("path"), skip)
    if segments:
        return stem_word(segments[0].lower())
    nouns = [part for part in name.lower().split("_") if part not in VERBS]
    return stem_word(nouns[0] if nouns else name.split("_")[0].lower())


def unit_word(name, tool, skip=0):
    """The word a unit is named after, before stemming (what a cluster label shows)."""
    tag = (tool.get("tag") or "").strip()
    if tag.lower() not in GENERIC_TAGS:
        return re.sub(r"\s+", " ", tag.lower()).split(" ")[0]
    segments = literal_segments(tool.get("path"), skip)
    if segments:
        return segments[0].lower()
    nouns = [part for part in name.lower().split("_") if part not in VERBS]
    return nouns[0] if nouns else name.split("_")[0].lower()


def second_segment(name, tool, skip=0):
    segments = literal_segments(tool.get("path"), skip)
    if len(segments) > 1:
        return segments[1].lower()
    return family(name)


def path_root(tool, skip=0):
    segments = literal_segments(tool.get("path"), skip)
    return segments[0].lower() if segments else None


class Builder:
    def __init__(self, config, probe, domain):
        self.display = {}
        self.settings = config["conglomerates"]
        self.config = config
        self.probe = probe
        self.domain = domain
        self.tools = probe["tools"]
        self.skip = constant_prefix([t for t in self.tools.values() if t["reachable"] and not t["plumbing"]])
        self.log = {"excluded": {}, "notes": []}

    # ---- 1. eligibility
    def eligible(self):
        out = []
        for name in sorted(self.tools):
            tool = self.tools[name]
            if not tool["reachable"]:
                reason = "gated" if tool.get("gated") else "unreachable"
            elif tool["plumbing"]:
                reason = "plumbing"
            elif tool["deprecated"]:
                reason = "deprecated"
            else:
                reason = None
            if reason:
                self.log["excluded"][name] = reason
            else:
                out.append(name)
        return out

    # ---- 2-3. units and unit graph
    def build_units(self, eligible):
        cap = self.settings["menu_cap"] - self.settings["always_on_max"]
        units = defaultdict(list)
        for name in eligible:
            unit = unit_of(name, self.tools[name], self.skip)
            units[unit].append(name)
            word = unit_word(name, self.tools[name], self.skip)
            if word.startswith(unit):
                self.display.setdefault(unit, word)
        for unit in sorted(units):
            members = units[unit]
            if len(members) <= cap:
                continue
            del units[unit]
            parts = defaultdict(list)
            for name in members:
                parts[second_segment(name, self.tools[name], self.skip)].append(name)
            for part, names in parts.items():
                if len(names) > cap:
                    for i, chunk in enumerate(self.chunks(names, cap)):
                        units[f"{unit}/{part}#{i + 1}"] = chunk
                else:
                    units[f"{unit}/{part}"] = names
        return {u: sorted(m) for u, m in units.items()}

    def chunks(self, names, cap):
        """Equal-sized chunks of an oversized group that keep each command family whole (all `bf_*` together), in family order; a family bigger than a chunk is cut by name."""
        names = sorted(names)
        count = math.ceil(len(names) / cap)
        target = math.ceil(len(names) / count)
        families = defaultdict(list)
        for name in names:
            families[family(name)].append(name)
        out, current = [], []
        for fam in sorted(families):
            group = families[fam]
            if len(group) > target:
                if current:
                    out.append(current)
                    current = []
                out.extend(group[i:i + target] for i in range(0, len(group), target))
            elif len(current) + len(group) > target and current:
                out.append(current)
                current = list(group)
            else:
                current += group
        if current:
            out.append(current)
        return out

    def tool_vectors(self, eligible):
        """TF-IDF vectors of the tools' names and descriptions (the product's own wording is the semantic signal)."""
        text = {t["name"]: t.get("description", "") for t in self.domain["tools"]}
        docs = {n: [w for w in WORD.findall((n.replace("_", " ") + " " + text.get(n, "")[:300]).lower()) if w not in STOP_WORDS] for n in eligible}
        df = Counter(w for words in docs.values() for w in set(words))
        total = max(1, len(docs))
        # wording shared by a fifth of all tools is the product's boilerplate ("retrieve ... expand relations"), not a topic
        docs = {n: [w for w in words if df[w] / total <= BOILERPLATE_SHARE] for n, words in docs.items()}
        df = Counter(w for words in docs.values() for w in set(words))
        vectors = {}
        for name, words in docs.items():
            counts = Counter(words)
            vec = {w: (1 + math.log(c)) * math.log((1 + total) / (1 + df[w])) for w, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            vectors[name] = {w: v / norm for w, v in vec.items()}
        return vectors

    def unit_cosines(self, units, eligible):
        vectors = self.tool_vectors(eligible)
        centroid = {}
        for unit, names in units.items():
            acc = Counter()
            for name in names:
                for w, v in vectors[name].items():
                    acc[w] += v
            norm = math.sqrt(sum(v * v for v in acc.values())) or 1.0
            centroid[unit] = {w: v / norm for w, v in acc.items()}
        out = {}
        keys = sorted(units)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                small, big = (centroid[a], centroid[b]) if len(centroid[a]) <= len(centroid[b]) else (centroid[b], centroid[a])
                out[(a, b)] = sum(v * big.get(w, 0.0) for w, v in small.items())
        return out

    def unit_graph(self, units, eligible):
        where = {name: unit for unit, names in units.items() for name in names}
        weights = defaultdict(float)
        consumers = defaultdict(set)
        for edge in self.probe["edges"]:
            if edge["to"] in where:
                for kind in edge["kinds"]:
                    consumers[kind].add(where[edge["to"]])
        for edge in self.probe["edges"]:
            a, b = edge["from"], edge["to"]
            if a in where and b in where and where[a] != where[b]:
                # an edge through an entity that many units use (a vehicle id) says little; one through a specific entity says a lot
                weights[tuple(sorted((where[a], where[b])))] += sum(1.0 / len(consumers[kind]) for kind in edge["kinds"]) / max(1, len(edge["kinds"]))
        roots = defaultdict(set)
        for unit, names in units.items():
            for name in names:
                if path_root(self.tools[name], self.skip):
                    roots[path_root(self.tools[name], self.skip)].add(unit)
        for related in roots.values():
            related = sorted(related)
            for i, a in enumerate(related):
                for b in related[i + 1:]:
                    weights[(a, b)] += 0.25
        cosines = self.unit_cosines(units, eligible)
        top_edge = max(weights.values(), default=0.0) or 1.0
        top_cos = max(cosines.values(), default=0.0) or 1.0
        graph = defaultdict(dict)
        for pair in set(weights) | set(cosines):
            value = AFFINITY_COSINE * cosines.get(pair, 0.0) / top_cos + (1 - AFFINITY_COSINE) * weights.get(pair, 0.0) / top_edge
            if value > 0:
                graph[pair[0]][pair[1]] = graph[pair[1]][pair[0]] = value
        return graph, where

    # ---- 4. always-on tools
    def always_on(self, eligible, where):
        consumers = defaultdict(set)
        eligible_set = set(eligible)
        for edge in self.probe["edges"]:
            if edge["from"] in eligible_set and edge["to"] in eligible_set and edge["from"] != edge["to"] \
                    and self.tools[edge["to"]].get("params", {}).get(edge["param"], {}).get("id"):      # only an id handed on is a lookup other tools lean on
                consumers[edge["from"]].add(where[edge["to"]])
        # the kind of entity a read lists (get_all_projects -> project) and the units whose tools need an id of that kind: a lookup the whole env leans on
        needed = defaultdict(set)
        for name in eligible:
            for param in self.tools[name]["required"]:
                for kind in stems(param, self.tools[name].get("path"))[:1]:
                    needed[kind].add(where[name])
        scored = []
        for name in eligible:
            tool = self.tools[name]
            if tool["class"] == "read" and not tool["required"]:
                nouns = {singular(w) for w in name.lower().split("_") if w not in VERBS and w not in LOOKUP_WORDS and len(w) > 2}
                by_kind = (needed.get(next(iter(nouns)), set()) - {where[name]}) if len(nouns) == 1 else set()     # only a lookup of one resource counts
                score = len(consumers.get(name, ())) + len(by_kind)
                if score >= self.settings["always_on_min_units"]:
                    scored.append((-score, name))
        scored.sort()
        return [name for _, name in scored[: self.settings["always_on_max"]]], {n: -s for s, n in scored}

    # ---- 5-8. conglomerates
    def build(self):
        eligible = self.eligible()
        self.log["eligible"] = len(eligible)
        units = self.build_units(eligible)
        graph, where = self.unit_graph(units, eligible)
        always, scores = self.always_on(eligible, where)
        cap = self.settings["menu_cap"]
        cluster_sets = []
        if len(eligible) <= self.settings["small_env_max"]:
            cluster_sets.append({"units": sorted(units), "tools": set(eligible)})
        else:
            writes = {u for u, names in units.items() if any(self.tools[n]["class"] == "write" for n in names)}
            seeds = sorted(writes, key=lambda u: (-len(units[u]), u)) if writes else sorted(u for u, names in units.items() if len(names) >= 3)
            covered, forced = set(), set()
            queue = list(seeds)
            while queue:
                seed = queue.pop(0)
                if seed not in forced and len(set(units[seed]) & covered) >= self.settings["skip_covered"] * len(units[seed]):
                    if not queue:
                        left = sorted((u for u in units if set(units[u]) - covered and set(units[u]) - set(always)), key=lambda u: (-len(set(units[u]) - covered), u))
                        queue = left[:1]
                        forced |= set(queue)                       # a unit picked to cover what is left is not skipped again
                    continue                                       # an earlier cluster grew over this unit already: a second cluster on it would repeat that one
                members, tools = [seed], set(units[seed])
                budget = cap - len(always)
                grown = True
                while grown and len(tools) < self.settings["target_size"]:
                    grown = False
                    options = sorted(((w * (2 if set(units[n]) - covered else 1), n) for u in members for n, w in graph[u].items() if n not in members),
                                     key=lambda x: (-x[0], x[1]))
                    for weight, neighbour in options:
                        fresh = len(set(units[neighbour]) - covered - tools)
                        if fresh < self.settings["min_new_share"] * len(units[neighbour]):
                            continue                               # a neighbour that is mostly in other clusters would only make this one overlap them
                        extra = set(units[neighbour]) - tools - set(always)
                        if len(tools | extra) <= budget and weight >= self.settings["min_edge_weight"]:
                            members.append(neighbour)
                            tools |= extra
                            grown = True
                            break
                cluster_sets.append({"units": members, "tools": tools - set(always)})
                covered |= tools
                if not queue:
                    left = sorted((u for u in units if set(units[u]) - covered and set(units[u]) - set(always)), key=lambda u: (-len(set(units[u]) - covered), u))
                    queue = left[:1]
                    forced |= set(queue)
            cluster_sets = self.merge_small(cluster_sets, units, graph, always)
        cluster_sets = self.dedupe(cluster_sets)
        return self.finish(cluster_sets, always, scores, eligible, units, where)

    def chain_len(self, tools):
        successors = defaultdict(set)
        for edge in self.probe["edges"]:
            if edge["from"] in tools and edge["to"] in tools and edge["from"] != edge["to"]:
                successors[edge["from"]].add(edge["to"])
        best, examples = 0, []

        def walk(node, path):
            nonlocal best
            if len(path) > best:
                best = len(path)
            if len(examples) < 6 and len(path) >= 2:
                examples.append(list(path))
            if len(path) >= CHAIN_DEPTH_LIMIT:
                return
            for nxt in sorted(successors[node]):
                if nxt not in path:
                    walk(nxt, [*path, nxt])

        for start in sorted(successors):
            walk(start, [start])
        examples = sorted(examples, key=lambda c: (-len(c), c))[:5]
        return best, examples

    def merge_small(self, clusters, units, graph, always):
        minimum, cap = self.settings["min_size"], self.settings["menu_cap"] - len(always)
        clusters = sorted(clusters, key=lambda c: (-len(c["tools"]), c["units"]))
        kept, leftovers = [], []
        for cluster in clusters:
            if len(cluster["tools"]) >= minimum:
                kept.append(cluster)
                continue
            best = None
            for other in kept:
                weight = sum(graph[u].get(v, 0) for u in cluster["units"] for v in other["units"])
                if weight >= self.settings["min_edge_weight"] and len(other["tools"] | cluster["tools"]) <= cap and (best is None or weight > best[0]):
                    best = (weight, other)
            if best:
                best[1]["units"] = sorted(set(best[1]["units"]) | set(cluster["units"]))
                best[1]["tools"] |= cluster["tools"]
            elif self.chain_len(cluster["tools"])[0] >= 2:
                kept.append(cluster)
            else:
                leftovers.append(cluster)
        # Small units with no edge to anything are not dropped: they are pooled into menus of their own, apart from the coherent clusters, so
        # every eligible tool appears in some menu. A pool too small to be a menu joins the cluster with the most room.
        while leftovers:
            pool, rest = {"units": [], "tools": set()}, []
            for cluster in leftovers:
                if len(pool["tools"] | cluster["tools"]) <= cap:
                    pool["units"] += cluster["units"]
                    pool["tools"] |= cluster["tools"]
                else:
                    rest.append(cluster)
            pool["units"] = sorted(pool["units"])
            room = [o for o in kept if len(o["tools"] | pool["tools"]) <= cap]
            if len(pool["tools"]) >= minimum or not room:
                kept.append(pool)
                self.log["notes"].append(f"pooled {len(pool['units'])} small units with no edges into one menu: {pool['units']}")
            else:
                target = min(room, key=lambda o: (-(cap - len(o["tools"])), o["units"]))
                target["units"] = sorted(set(target["units"]) | set(pool["units"]))
                target["tools"] |= pool["tools"]
            leftovers = rest
        return kept

    def dedupe(self, clusters):
        clusters = sorted(clusters, key=lambda c: (-len(c["tools"]), sorted(c["tools"])))
        kept = []
        for cluster in clusters:
            if any(len(cluster["tools"] & o["tools"]) / len(cluster["tools"] | o["tools"]) >= self.settings["dedupe_jaccard"] for o in kept):
                self.log["notes"].append(f"dropped duplicate cluster {cluster['units']}")
                continue
            kept.append(cluster)
        return kept

    # ---- 9-11. profile and output
    def policy_rules(self):
        text = self.domain.get("policy") or ""
        return [line.strip("- ").strip() for line in text.splitlines() if line.strip().startswith("-")]

    def finish(self, clusters, always, scores, eligible, units, where):
        rules = self.policy_rules()
        env_role = self.config["envs"][self.probe["env"]]["role"]
        out, seen_labels = [], set()
        for cluster in sorted(clusters, key=lambda c: (-len(c["tools"]), sorted(c["tools"]))):
            members = sorted(cluster["tools"] | set(always))
            digest = hashlib.sha256(json.dumps(members).encode()).hexdigest()[:6]
            words = Counter(w for u in cluster["units"] for w in re.findall(r"[a-z]{3,}\d*", self.display.get(u.split("/")[0], u.split("/")[0])) if w not in LABEL_STOP)
            ranked = [w for w, _ in sorted(words.items(), key=lambda x: (-x[1], x[0]))]
            if len(ranked) < 3:                                    # units that are only an API number (`tmf641`) say nothing: add what the tools are about
                nouns = Counter(w for n in cluster["tools"] for w in re.findall(r"[a-z]{3,}", n) if w not in LABEL_STOP and w not in VERBS and not re.fullmatch(r"tmf\d*", w) and w not in ranked)
                ranked += [w for w, _ in sorted(nouns.items(), key=lambda x: (-x[1], x[0]))[: 3 - len(ranked)]]
            label = "-".join(ranked[:3]) or "misc"
            if label in seen_labels:                               # two clusters of one env must not share a label: name the second by the nouns its tools use most
                nouns = Counter(w for n in cluster["tools"] for w in re.findall(r"[a-z]{2,}", n) if w not in LABEL_STOP and w not in VERBS and w not in ranked[:3])
                label = "-".join([*ranked[:2], *[w for w, _ in sorted(nouns.items(), key=lambda x: (-x[1], x[0]))[:1]]]) or label
                while label in seen_labels:
                    label += "2"
            seen_labels.add(label)
            chain, examples = self.chain_len(set(members))
            reads = [n for n in members if self.tools[n]["class"] == "read"]
            writes = [n for n in members if self.tools[n]["class"] == "write"]
            on_chain = {n for c in examples for n in c}
            miss_param = sorted(n for n in members if any(not self.tools[n]["params"].get(p, {}).get("id") and not self.tools[n]["params"].get(p, {}).get("enum")
                                                         for p in self.tools[n]["required"]))
            words_in = {w for n in members for w in re.findall(r"[a-z]{4,}", (n + " " + (self.tools[n].get("path") or "")).lower())}
            matched = [r for r in rules if len(words_in & set(re.findall(r"[a-z]{4,}", r.lower()))) >= 2]
            families = ["single_turn", "abstention"]
            if writes or chain >= 2 or is_read_only(self.tools):
                families.append("mt_state")
            if miss_param:
                families.append("miss_param")
            if on_chain:
                families.append("miss_func")
            if writes and len(matched) >= 3:
                families.append("policy_dialogue")
            if env_role == "web_search":
                families.append("web_search")
            if env_role.startswith("memory"):
                families.append("memory")
            out.append({
                "id": f"{self.probe['env']}:{label}:{digest}", "label": label, "units": sorted(cluster["units"]),
                "tools": members, "always_on": list(always), "n_tools": len(members), "n_reads": len(reads), "n_writes": len(writes),
                "longest_chain": chain, "chain_examples": examples, "miss_param_tools": miss_param[:20], "miss_func_tools": sorted(on_chain),
                "policy_rules": matched[:12], "drifting": self.probe["drift"]["drifting"], "families": families,
                "weight": round(math.sqrt(len(members)) * (1 + chain), 3),
            })
        total = sum(c["weight"] for c in out) or 1
        for cluster in out:
            cluster["weight"] = round(cluster["weight"] / total, 4)
        covered = {n for c in out for n in c["tools"]}
        writes_all = [n for n in eligible if self.tools[n]["class"] == "write"]
        return {
            "env": self.probe["env"], "method_version": self.config["method_version"], "probe_domain_hash": self.probe["domain_hash"],
            "eligible": len(eligible), "excluded": dict(sorted(self.log["excluded"].items())),
            "excluded_by_reason": dict(Counter(self.log["excluded"].values())), "always_on": always, "always_on_scores": {n: scores[n] for n in always},
            "units": {u: len(m) for u, m in sorted(units.items())},
            "coverage": {"tools": round(len(covered & set(eligible)) / max(1, len(eligible)), 3),
                         "writes": round(len(covered & set(writes_all)) / max(1, len(writes_all)), 3),
                         "uncovered_writes": sorted(set(writes_all) - covered)},
            "notes": self.log["notes"], "conglomerates": out,
        }


def build_env(config, env_id, probe_dir, out_dir, graph_free=False):
    """`graph_free`: the menus the no-graph arms use. The probe's verified edges are dropped, so clusters come from the tools'
    names, descriptions and paths only, always-on tools from the required-parameter rule, and the weight has no chain length."""
    root = multistep_root(config)
    probe = json.loads((Path(probe_dir) / f"{env_id}.json").read_text())
    if graph_free:
        probe["edges"] = []
    result = Builder(config, probe, load_domain(root, env_id)).build()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"{env_id}.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", action="append")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--graph-free", action="store_true")
    parser.add_argument("--config")
    options = parser.parse_args(argv)
    config = load_config(options.config)
    runs = Path(__file__).resolve().parents[1] / config["runs_dir"]
    for env_id in (list(config["envs"]) if options.all else options.env or []):
        result = build_env(config, env_id, runs / "probe", runs / ("conglomerates_free" if options.graph_free else "conglomerates"), options.graph_free)
        sizes = sorted((c["n_tools"] for c in result["conglomerates"]), reverse=True)
        print(f"{env_id}: eligible {result['eligible']} conglomerates {len(sizes)} sizes {sizes[:12]} always-on {len(result['always_on'])} "
              f"coverage tools {result['coverage']['tools']:.0%} writes {result['coverage']['writes']:.0%}")


if __name__ == "__main__":
    main()
