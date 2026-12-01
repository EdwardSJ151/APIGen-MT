"""Command-line entry point for source-grounded APIGen-MT synthesis."""

import argparse
import importlib
import json
import os
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
import requests

from apigen_mt_blueprints import (
    DataRejected, World, dump, generate_blueprint,
    recombine, sample_context, summarize_effects,
)
from apigen_mt_rollouts import rollout, sft_rows, transcript_key
from generate_step_by_step import _append_datapoint
from llm_request_helpers import is_deepseek_endpoint, retry_delay


STRATA_URL = os.environ.get("STRATA_CHAT_URL")
KINDS = {"single_call", "parallel", "multi_step", "multi_turn", "clarification",
         "no_tool", "infeasible", "policy", "recovery"}


class Chat:
    def __init__(self, url, model, api_key, strata=False):
        self.url = url
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        if strata:
            self.headers["ngrok-skip-browser-warning"] = "true"
        self.strata = strata
        self.models = set()
        self.tokens = Counter()
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, messages, **options):
        payload = {"model": self.model, "messages": messages, "max_tokens": 1536,
                   "temperature": 0.3, **options}
        if self.strata:
            payload["reasoning_effort"] = "none"
        elif is_deepseek_endpoint(self.url) and "thinking" not in payload:
            payload["thinking"] = {"type": "disabled"}
        for attempt in range(3):
            try:
                response = requests.post(self.url, headers=self.headers, json=payload,
                                         timeout=(10, 90), allow_redirects=False)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                if attempt == 2:
                    raise RuntimeError("Model endpoint connection failed") from None
            else:
                if response.status_code == 200:
                    try:
                        result = response.json()
                    except ValueError as error:
                        raise RuntimeError("Invalid JSON from chat completion endpoint") from error
                    if not isinstance(result, dict):
                        raise RuntimeError("Invalid chat completion payload")
                    with self._lock:
                        if result.get("model"):
                            self.models.add(result["model"])
                        self.calls += 1
                        self.tokens.update({name: value for name, value in result.get("usage", {}).items()
                                            if name.endswith("_tokens") and isinstance(value, int)})
                    try:
                        choice = result["choices"][0]
                        if choice.get("finish_reason") in {"length", "content_filter"}:
                            return {}
                        return choice["message"]
                    except (KeyError, IndexError, TypeError) as error:
                        raise RuntimeError("Malformed chat completion response") from error
                if response.status_code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                    snippet = (response.text or "").strip()[:300]
                    raise RuntimeError(
                        f"Chat completion returned HTTP {response.status_code}: {snippet}"
                    )
            time.sleep(retry_delay(2, attempt, 8, 0.25, random.uniform))
        raise RuntimeError("Chat completion retry budget exhausted")


def load_worlds(path):
    manifest = json.loads(path.read_text())
    if package_root := manifest.get("python_path"):
        sys.path.append(str((path.parent / package_root).resolve()))
    held_out = set(manifest.get("holdout_families", []))
    ids = set()
    worlds = []
    for spec in manifest["worlds"]:
        spec = dict(spec)
        if spec["id"] in ids:
            raise ValueError(f"Duplicate world ID {spec['id']}")
        ids.add(spec["id"])
        if spec["family"] in held_out:
            continue
        module, _, name = spec.pop("factory").partition(":")
        kwargs = spec.pop("factory_args", {})
        if fixture := spec.pop("fixture", None):
            kwargs["fixture"] = json.loads((path.parent / fixture).read_text())
        factory = getattr(importlib.import_module(module), name)
        if set(spec["kinds"]) - KINDS:
            raise ValueError(f"Unrecognized scenario kind for {spec['id']}")
        worlds.append(World(env=factory(**kwargs), **spec))
    if not worlds:
        raise ValueError("Manifest has no training worlds after family holdout")
    return worlds


def generate(worlds, chat, student, output, rounds, seed, report=None, workers=1, bon=4):
    summary = Counter()
    by_world = {world.id: Counter() for world in worlds}
    parents = {}
    seen_blueprints = set()
    lock = threading.Lock()
    parallel_inner = workers > 1

    def append(file, values):
        _append_datapoint(str(output / (file + ".jsonl")), values)

    def reject(world, stage, error, **identity):
        with lock:
            summary[f"{stage}_rejected"] += 1
            by_world[world.id][f"{stage}_rejected"] += 1
            append("rejections", {"world_id": world.id, "stage": stage,
                                  "reason": str(error), **identity})

    def collect(world, blueprint, evidence, reviews, context, parent_ids):
        identity = dump([world.id, context["persona"], blueprint.model_dump()])
        with lock:
            if identity in seen_blueprints:
                summary["blueprint_rejected"] += 1
                by_world[world.id]["blueprint_rejected"] += 1
                append("rejections", {"world_id": world.id, "stage": "blueprint",
                                      "reason": "Duplicate validated blueprint"})
                return None
            seen_blueprints.add(identity)
            summary["blueprints"] += 1
            by_world[world.id]["blueprints"] += 1
            blueprint_id = f"{world.id}-{summary['blueprints']:06d}"
            task = blueprint.model_dump()
            compact_checks = {**evidence, "effects": summarize_effects(evidence["effects"])}
            append("blueprints", {"id": blueprint_id, "world_id": world.id, "family": world.family,
                                  "seed": world.seed, "kind": context["kind"],
                                  "persona": context["persona"], "parents": parent_ids,
                                  "task": task, "checks": compact_checks, "votes": reviews})
            world.examples.append({"task": task, "tools": list(dict.fromkeys(
                [step.tool for step in blueprint.a_gt] + [item.call.tool for item in blueprint.evidence]))})

        def run_attempt(attempt):
            recovery_actor = student if context["kind"] == "recovery" and attempt == 3 else None
            if context["kind"] == "recovery" and attempt == 3 and not student:
                with lock:
                    summary["recovery_attempts_skipped"] += 1
                return None
            rollout_context = context if recovery_actor or context["kind"] != "recovery" else {
                **context, "kind": "standard",
            }
            with lock:
                summary["rollout_attempts"] += 1
                by_world[world.id]["rollout_attempts"] += 1
            try:
                episode = rollout(
                    world, blueprint, evidence, rollout_context, chat, recovery_actor,
                    bon=bon, parallel=parallel_inner,
                )
                return attempt, rollout_context, episode, transcript_key(episode)
            except DataRejected as error:
                reject(world, "rollout", error, blueprint_id=blueprint_id, attempt=attempt)
                return None

        if parallel_inner:
            with ThreadPoolExecutor(max_workers=3) as pool:
                results = list(pool.map(run_attempt, range(1, 4)))
        else:
            results = [run_attempt(attempt) for attempt in range(1, 4)]

        seen = set()
        for item in results:
            if item is None:
                continue
            attempt, rollout_context, episode, key = item
            if key in seen:
                reject(world, "rollout", DataRejected("Duplicate transcript"),
                       blueprint_id=blueprint_id, attempt=attempt)
                continue
            seen.add(key)
            episode.update(id=f"{blueprint_id}-{attempt}", blueprint_id=blueprint_id,
                           family=world.family, world_id=world.id,
                           kind=rollout_context["kind"])
            with lock:
                append("episodes", episode)
                for row in sft_rows(episode):
                    append("sft", row)
                    summary["sft_rows"] += 1
                counts = {"episodes": 1,
                          "user_turns": sum(message["role"] == "user" for message in episode["messages"]),
                          "assistant_turns": sum(message["role"] == "assistant" for message in episode["messages"]),
                          "tool_calls": len(episode["trace"]), "recoveries": int(episode["recovery"])}
                summary.update(counts)
                by_world[world.id].update(counts)
        return blueprint_id

    def run_task(round_index, world, rng):
        with lock:
            summary["blueprint_attempts"] += 1
            by_world[world.id]["blueprint_attempts"] += 1
            kind = world.kinds[round_index % len(world.kinds)]
            context = sample_context(world, rng, kind)
        try:
            blueprint, evidence, reviews = generate_blueprint(world, context, chat, parallel=parallel_inner)
        except DataRejected as error:
            reject(world, "blueprint", error)
            return
        identifier = collect(world, blueprint, evidence, reviews, context, [])
        if identifier is None or kind in {"no_tool", "infeasible", "recovery"}:
            return
        group = (world.id, context["persona"], dump(context["records"]))
        with lock:
            pool = parents.setdefault(group, [])
            parent_pair = pool[-1] if pool else None
            pool.append((identifier, blueprint))
        if parent_pair:
            first_id, first = parent_pair
            pair = (first_id, identifier)
            combined_context = {**context, "kind": "recombined"}
            with lock:
                summary["recombination_attempts"] += 1
            try:
                joined, effects, votes = recombine(
                    world, [first, blueprint], combined_context, chat,
                )
            except DataRejected as error:
                reject(world, "recombination", error, parents=list(pair))
            else:
                if collect(world, joined, effects, votes, combined_context, list(pair)):
                    with lock:
                        summary["recombined_blueprints"] += 1

    if workers <= 1:
        rng = random.Random(seed)
        for round_index in range(rounds):
            for world in worlds:
                run_task(round_index, world, rng)
            if report:
                report(summary, by_world)
    else:
        tasks = [
            (round_index, world, random.Random(seed + round_index * len(worlds) + w_idx))
            for round_index in range(rounds)
            for w_idx, world in enumerate(worlds)
        ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_task, r_idx, w, r) for r_idx, w, r in tasks]
            for future in as_completed(futures):
                future.result()
                if report:
                    with lock:
                        report(dict(summary), {k: dict(v) for k, v in by_world.items()})
    return summary, by_world


def build_teacher(model_override=None):
    """Build the teacher Chat client from Strata or DeepSeek environment variables."""
    strata_key = os.environ.get("STRATA_API_KEY")
    strata_url = os.environ.get("STRATA_CHAT_URL")
    if strata_key and strata_url:
        return Chat(strata_url, model_override or "strata", strata_key, strata=True)
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    if deepseek_key:
        chat_url = os.environ.get("DEEPSEEK_CHAT_URL")
        if not chat_url:
            base = os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1").rstrip("/")
            chat_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        model = model_override or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
        return Chat(chat_url, model, deepseek_key, strata=False)
    raise ValueError(
        "Set DEEPSEEK_API_KEY (or both STRATA_API_KEY and STRATA_CHAT_URL)"
    )


def main(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--rounds", type=int, default=8, help="Blueprint proposals per world")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kind", choices=sorted(KINDS), help="Pilot one scenario kind")
    parser.add_argument("--model", help="Override teacher model name (e.g., deepseek-flash)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent round workers (default: 1)")
    parser.add_argument("--bon", type=int, default=4, help="Best-of-N user simulation candidates (default: 4)")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.bon < 1:
        parser.error("--bon must be positive")
    try:
        teacher = build_teacher(args.model)
    except ValueError as error:
        parser.error(str(error))
    worlds = load_worlds(args.manifest.resolve())
    if args.kind:
        worlds = [world for world in worlds if args.kind in world.kinds]
        if not worlds:
            parser.error("No training world supports the requested scenario kind")
        for world in worlds:
            world.kinds = [args.kind]
    student_url = os.environ.get("STUDENT_CHAT_URL")
    student = (Chat(student_url, os.environ.get("STUDENT_MODEL", "Qwen/Qwen3.5-4B"),
                    os.environ.get("STUDENT_API_KEY")) if student_url else None)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def report(summary, by_world):
        record = {"counts": summary, "by_world": by_world, "seed": args.seed,
                  "manifest": str(args.manifest.resolve()), "kind": args.kind,
                  "workers": args.workers, "bon": args.bon,
                  "elapsed_seconds": round(time.monotonic() - started, 2),
                  "teacher_models": sorted(teacher.models),
                  "teacher_calls": teacher.calls, "teacher_tokens": dict(teacher.tokens),
                  "student_models": sorted(student.models) if student else [],
                  "review": "three same-model samples, per-criterion majority"}
        (args.output / "summary.json").write_text(json.dumps(record, indent=2) + "\n")
        print(dump(summary), flush=True)

    summary, _ = generate(
        worlds, teacher, student, args.output, args.rounds, args.seed, report,
        workers=args.workers, bon=args.bon,
    )
    return 0 if summary["episodes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
