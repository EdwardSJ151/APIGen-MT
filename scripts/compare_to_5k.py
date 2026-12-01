#!/usr/bin/env python3
"""Compare an APIGen-MT run against the APIGen-MT-5k reference metrics."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import tiktoken


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def _load_tokenizer():
    try:
        enc = tiktoken.get_encoding("o200k_base")
        return enc, "o200k_base"
    except Exception:
        return None, "approx_chars_div_4"


def _count_tokens(enc, text: str) -> int:
    if not text:
        return 0
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    return max(1, (len(text) + 3) // 4)


def analyze_run(run_dir: Path, manifest_path: Path | None = None, elapsed_seconds: float | None = None) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    blueprints = _read_jsonl(run_dir / "blueprints.jsonl")
    episodes = _read_jsonl(run_dir / "episodes.jsonl")
    sft = _read_jsonl(run_dir / "sft.jsonl")
    rejections = _read_jsonl(run_dir / "rejections.jsonl")

    enc, tokenizer_name = _load_tokenizer()

    # Infer read/write class from manifest/tool specs if available
    write_tools: set[str] = set()
    read_tools: set[str] = set()
    if manifest_path and manifest_path.exists():
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from apigen_mt_cli import load_worlds

        for world in load_worlds(manifest_path.resolve()):
            for name, spec in world.tools.items():
                if spec.get("class") == "write":
                    write_tools.add(name)
                else:
                    read_tools.add(name)

    n_messages, n_users, n_asst, n_calls, n_reads, n_writes = [], [], [], [], [], []
    tok_system, tok_tools, tok_user, tok_asst_text, tok_asst_calls, tok_obs, tok_total = [], [], [], [], [], [], []
    tool_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    replay_verified = 0
    stop_leaks = 0
    error_calls = 0
    total_calls = 0
    trajs_with_error = 0
    multi_write_trajs = 0
    zero_write_trajs = 0
    parallel_batches = 0
    total_batches = 0

    for ep in episodes:
        kind_counts[ep.get("kind", "unknown")] += 1
        if ep.get("verification", {}).get("replay", {}).get("status") == "verified":
            replay_verified += 1

        msgs = ep.get("messages", [])
        trace = ep.get("trace", [])
        n_messages.append(len(msgs))
        n_users.append(sum(1 for m in msgs if m.get("role") == "user"))
        n_asst.append(sum(1 for m in msgs if m.get("role") == "assistant"))
        n_calls.append(len(trace))

        ep_writes = 0
        ep_reads = 0
        ep_err = False
        for entry in trace:
            total_calls += 1
            tname = entry["tool"]
            tool_counts[tname] += 1
            if tname in write_tools:
                ep_writes += 1
            else:
                ep_reads += 1
            if entry.get("result", {}).get("ok") is not True:
                error_calls += 1
                ep_err = True
        if ep_err:
            trajs_with_error += 1
        if ep_writes == 0:
            zero_write_trajs += 1
        elif ep_writes > 1:
            multi_write_trajs += 1
        n_writes.append(ep_writes)
        n_reads.append(ep_reads)

        # Token breakdown matching APIGen-MT-5k-analysis
        t_sys = 0
        t_tools = _count_tokens(enc, json.dumps(ep.get("tools", []), ensure_ascii=False))
        t_usr = 0
        t_atext = 0
        t_acall = 0
        t_obs = 0
        for m in msgs:
            role = m.get("role")
            content = m.get("content") or ""
            if "###STOP###" in content:
                stop_leaks += 1
            if role == "system":
                t_sys += _count_tokens(enc, content)
            elif role == "user":
                t_usr += _count_tokens(enc, content)
            elif role == "tool":
                t_obs += _count_tokens(enc, content)
            elif role == "assistant":
                if content:
                    t_atext += _count_tokens(enc, content)
                if m.get("tool_calls"):
                    total_batches += 1
                    if len(m["tool_calls"]) > 1:
                        parallel_batches += 1
                    t_acall += _count_tokens(enc, json.dumps(m["tool_calls"], ensure_ascii=False))

        tok_system.append(t_sys)
        tok_tools.append(t_tools)
        tok_user.append(t_usr)
        tok_asst_text.append(t_atext)
        tok_asst_calls.append(t_acall)
        tok_obs.append(t_obs)
        tok_total.append(t_sys + t_tools + t_usr + t_atext + t_acall + t_obs)

    counts = summary.get("counts", {})
    bp_attempts = counts.get("blueprint_attempts", 0)
    bp_accepted = counts.get("blueprints", len(blueprints))
    ro_attempts = counts.get("rollout_attempts", 0)
    ro_accepted = counts.get("episodes", len(episodes))

    rej_by_stage = Counter(r.get("stage", "unknown") for r in rejections)
    rej_reasons = Counter((r.get("stage", ""), r.get("reason", "")[:120]) for r in rejections)

    sum_tok_total = sum(tok_total) or 1
    sft_call_rows = sum(1 for row in sft if row.get("target_type") == "tool_call")

    return {
        "timing": {
            "elapsed_seconds": elapsed_seconds,
            "seconds_per_episode": (elapsed_seconds / len(episodes)) if (elapsed_seconds and episodes) else None,
            "seconds_per_api_call": (elapsed_seconds / summary.get("teacher_calls", 0))
            if (elapsed_seconds and summary.get("teacher_calls")) else None,
            "tokenizer": tokenizer_name,
        },
        "pipeline": {
            "teacher_models": summary.get("teacher_models", []),
            "teacher_calls": summary.get("teacher_calls", 0),
            "teacher_tokens": summary.get("teacher_tokens", {}),
            "blueprint_attempts": bp_attempts,
            "blueprints_accepted": bp_accepted,
            "blueprint_pass_rate": bp_accepted / bp_attempts if bp_attempts else 0.0,
            "recombination_attempts": counts.get("recombination_attempts", 0),
            "recombined_blueprints": counts.get("recombined_blueprints", 0),
            "rollout_attempts": ro_attempts,
            "episodes_accepted": ro_accepted,
            "rollout_pass_rate": ro_accepted / ro_attempts if ro_attempts else 0.0,
            "sft_rows": len(sft),
            "sft_tool_call_share": sft_call_rows / len(sft) if sft else 0.0,
            "rejections_by_stage": dict(rej_by_stage),
            "top_rejection_reasons": [
                {"stage": st, "reason": rsn, "count": cnt}
                for (st, rsn), cnt in rej_reasons.most_common(8)
            ],
        },
        "integrity": {
            "episodes": len(episodes),
            "replay_verified_rate": replay_verified / len(episodes) if episodes else 0.0,
            "stop_token_leaks": stop_leaks,
            "error_call_share": error_calls / total_calls if total_calls else 0.0,
            "trajectory_error_share": trajs_with_error / len(episodes) if episodes else 0.0,
            "off_schema_call_share": 0.0,  # enforced by execute_batch
        },
        "shape": {
            "messages_mean": _mean(n_messages),
            "messages_median": _median(n_messages),
            "user_turns_mean": _mean(n_users),
            "assistant_turns_mean": _mean(n_asst),
            "tool_calls_mean": _mean(n_calls),
            "read_calls_mean": _mean(n_reads),
            "write_calls_mean": _mean(n_writes),
            "parallel_batch_share": parallel_batches / total_batches if total_batches else 0.0,
            "tokens_total_mean": _mean(tok_total),
            "tokens_total_median": _median(tok_total),
            "tokens_total_max": max(tok_total) if tok_total else 0,
            "token_share": {
                "system": sum(tok_system) / sum_tok_total,
                "tools": sum(tok_tools) / sum_tok_total,
                "fixed_prompt": (sum(tok_system) + sum(tok_tools)) / sum_tok_total,
                "user": sum(tok_user) / sum_tok_total,
                "assistant_text": sum(tok_asst_text) / sum_tok_total,
                "assistant_calls": sum(tok_asst_calls) / sum_tok_total,
                "observations": sum(tok_obs) / sum_tok_total,
            },
        },
        "diversity": {
            "kinds": dict(kind_counts),
            "distinct_tools_used": len(tool_counts),
            "tool_counts": dict(tool_counts.most_common()),
            "zero_write_share": zero_write_trajs / len(episodes) if episodes else 0.0,
            "multi_write_share": multi_write_trajs / len(episodes) if episodes else 0.0,
        },
        "samples": [
            {
                "id": ep.get("id"),
                "kind": ep.get("kind"),
                "user_turns": sum(1 for m in ep.get("messages", []) if m.get("role") == "user"),
                "tools_called": [e["tool"] for e in ep.get("trace", [])],
                "first_user": next((m["content"] for m in ep.get("messages", []) if m.get("role") == "user"), ""),
                "final_assistant": next((m.get("content") or "" for m in reversed(ep.get("messages", [])) if m.get("role") == "assistant"), "")[:240],
            }
            for ep in episodes[:4]
        ],
    }


def _val(obj, key="all", default=0.0):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        nums = [v for v in obj.values() if isinstance(v, (int, float))]
        return sum(nums) / len(nums) if nums else default
    return obj if isinstance(obj, (int, float)) else default


def format_markdown(run_metrics: dict, ref: dict) -> str:
    t = run_metrics["timing"]
    p = run_metrics["pipeline"]
    i = run_metrics["integrity"]
    s = run_metrics["shape"]
    d = run_metrics["diversity"]
    ref_shape = ref.get("shape", {})
    ref_tok = ref.get("tokens", {})
    ref_tok_share = ref_tok.get("share", {})
    ref_err = ref.get("errors", {})
    ref_conf = ref.get("conformance", {})
    ref_split = ref.get("training_split", {})
    ref_writes = ref.get("writes", {})

    ref_fixed = ref_tok_share.get("tokens_system", 0.207) + ref_tok_share.get("tokens_tools", 0.432)
    ref_obs = ref_tok_share.get("tokens_observation", 0.221)
    ref_asst = ref_tok_share.get("tokens_gpt", 0.087) + ref_tok_share.get("tokens_function_call", 0.029)

    lines = [
        "# Plaid Smoke Test vs. APIGen-MT-5k Comparison",
        "",
        "## 1. Pipeline Yield & Cost",
        f"- **Teacher model:** {', '.join(p['teacher_models']) or 'unknown'}",
        f"- **Teacher API calls:** {p['teacher_calls']} | **Tokens:** {json.dumps(p['teacher_tokens'])}",
        f"- **Phase 1 (Blueprints):** {p['blueprints_accepted']}/{p['blueprint_attempts']} ({p['blueprint_pass_rate']:.1%}) *(Paper reports ~70%)*",
        f"- **Recombinations:** {p['recombined_blueprints']}/{p['recombination_attempts']}",
        f"- **Phase 2 (Rollouts):** {p['episodes_accepted']}/{p['rollout_attempts']} ({p['rollout_pass_rate']:.1%}) *(Paper reports ~67%)*",
        f"- **SFT rows generated:** {p['sft_rows']} ({p['sft_tool_call_share']:.1%} tool-call targets vs. {ref_split.get('call_share', 0.48):.1%} in 5k)",
        "",
        "## 2. Quantitative Comparison Table",
        "| Metric | Plaid Smoke Test | APIGen-MT-5k (Reference) |",
        "|---|---:|---:|",
        f"| Trajectories (episodes) | {i['episodes']} | {ref.get('overview', {}).get('n_records', 5000)} |",
        f"| Deterministic replay verified | {i['replay_verified_rate']:.1%} | N/A (not replayed in release) |",
        f"| Avg messages / trajectory | {s['messages_mean']:.2f} (med {s['messages_median']:.1f}) | {_val(ref_shape.get('n_turns_mean')):.2f} (med {_val(ref_shape.get('n_turns_median')):.1f}) |",
        f"| Avg user turns / trajectory | {s['user_turns_mean']:.2f} | {_val(ref_shape.get('n_human_mean')):.2f} |",
        f"| Avg assistant turns / trajectory | {s['assistant_turns_mean']:.2f} | {_val(ref_shape.get('n_gpt_mean')) + _val(ref_shape.get('n_calls_mean')):.2f} |",
        f"| Avg tool calls / trajectory | {s['tool_calls_mean']:.2f} (read {s['read_calls_mean']:.2f}, write {s['write_calls_mean']:.2f}) | {_val(ref_shape.get('n_calls_mean')):.2f} |",
        f"| Median total tokens (`{t['tokenizer']}`) | {s['tokens_total_median']:.0f} (max {s['tokens_total_max']}) | {ref_tok.get('p50', 0):.0f} (max {ref_tok.get('max', 0):.0f}) |",
        f"| Fixed prompt token share (sys+tools) | {s['token_share']['fixed_prompt']:.1%} | {ref_fixed:.1%} |",
        f"| Observations token share | {s['token_share']['observations']:.1%} | {ref_obs:.1%} |",
        f"| Assistant output token share | {s['token_share']['assistant_text'] + s['token_share']['assistant_calls']:.1%} | {ref_asst:.1%} |",
        f"| Tool error call share | {i['error_call_share']:.1%} | {ref_err.get('error_call_share', 0):.1%} |",
        f"| Off-schema tool call share | {i['off_schema_call_share']:.1%} | {ref_conf.get('off_schema_call_share', 0):.1%} |",
        f"| `###STOP###` leaks | {i['stop_token_leaks']} | {ref.get('endings', {}).get('stop_turns', 63)} |",
        f"| Multi-write trajectories | {d['multi_write_share']:.1%} | retail {ref_writes.get('share_multi_write', {}).get('retail', 0):.1%} / airline {ref_writes.get('share_multi_write', {}).get('airline', 0):.1%} |",
        f"| Zero-write trajectories | {d['zero_write_share']:.1%} | retail {ref_writes.get('share_zero_write', {}).get('retail', 0):.1%} / airline {ref_writes.get('share_zero_write', {}).get('airline', 0):.1%} |",
    ]
    if t.get("elapsed_seconds") and i["episodes"]:
        sec = t["elapsed_seconds"]
        sec_per_ep = t["seconds_per_episode"]
        sec_per_call = t["seconds_per_api_call"] or 0.0
        calls_per_ep = p["teacher_calls"] / i["episodes"]
        # Improved yield estimate: if rollout pass rate improves from observed 16.7% to ~50% (fixing policy/infeasible & BoN)
        improved_factor = (0.50 / max(p["rollout_pass_rate"], 0.01))
        improved_sec_per_ep = sec_per_ep / improved_factor
        lines.extend([
            "",
            "## 3. Timing & 5k–10k Scaling Projections",
            f"- **Observed wall-clock time:** {sec:.0f}s ({sec/60:.1f} min) for 8 rounds -> {i['episodes']} episodes ({sec_per_ep:.1f}s/episode, {sec_per_call:.2f}s/API call, {calls_per_ep:.0f} API calls/accepted episode).",
            "",
            "| Scenario | Sec / Episode | Time for 5,000 Episodes | Time for 10,000 Episodes |",
            "|---|---:|---:|---:|",
            f"| Current sequential (1 worker, {p['rollout_pass_rate']:.1%} rollout yield) | {sec_per_ep:.1f}s | {5000*sec_per_ep/3600:.1f} hrs ({5000*sec_per_ep/86400:.1f} days) | {10000*sec_per_ep/3600:.1f} hrs ({10000*sec_per_ep/86400:.1f} days) |",
            f"| Parallel 16 workers (current yield) | {sec_per_ep/16:.1f}s | {5000*sec_per_ep/16/3600:.1f} hrs | {10000*sec_per_ep/16/3600:.1f} hrs |",
            f"| Tuned yield (~50% rollout pass) + 16 workers | {improved_sec_per_ep/16:.1f}s | {5000*improved_sec_per_ep/16/3600:.1f} hrs | {10000*improved_sec_per_ep/16/3600:.1f} hrs |",
            f"| Tuned yield (~50%) + BoN=2 + 32 workers | {improved_sec_per_ep*0.65/32:.1f}s | {5000*improved_sec_per_ep*0.65/32/3600:.1f} hrs | {10000*improved_sec_per_ep*0.65/32/3600:.1f} hrs |",
        ])
    lines.extend([
        "",
        "## 4. Diversity & Rejections",
        f"- **Scenario kinds accepted:** {json.dumps(d['kinds'])}",
        f"- **Distinct tools used:** {d['distinct_tools_used']}/18 — {json.dumps(d['tool_counts'])}",
        f"- **Rejections by stage:** {json.dumps(p['rejections_by_stage'])}",
    ])
    if p["top_rejection_reasons"]:
        lines.append("- **Top rejection reasons:**")
        for item in p["top_rejection_reasons"]:
            lines.append(f"  - `[{item['stage']}]` ({item['count']}x): {item['reason']}")
    if run_metrics["samples"]:
        lines.extend(["", "## 4. Sample Episodes"])
        for smp in run_metrics["samples"]:
            lines.append(
                f"- **{smp['id']}** (`{smp['kind']}`, {smp['user_turns']} user turns, tools={smp['tools_called']}): "
                f"User: \"{smp['first_user'][:120]}\" -> Final: \"{smp['final_assistant'][:140]}\""
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-metrics", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--elapsed-seconds", type=float, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    ref = json.loads(args.reference_metrics.read_text(encoding="utf-8"))
    run_metrics = analyze_run(args.run_dir, args.manifest, args.elapsed_seconds)
    report = format_markdown(run_metrics, ref)
    print(report)
    if args.output_md:
        args.output_md.write_text(report, encoding="utf-8")
    if args.output_json:
        args.output_json.write_text(json.dumps(run_metrics, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
