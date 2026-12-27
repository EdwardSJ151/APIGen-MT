"""GRPO on accepted blueprints with TRL's AsyncGRPOTrainer (trl>=1.20): vLLM serves on one GPU, the trainer runs on another.

Every rollout plays one blueprint: its tool menu and scripted user turns, a fresh env, and the model answering through the vLLM server. The
reward is v1_acceptance's verdict on the episode (v1_rl). The model sees no system message, in instruct mode, as in the SFT rows and the benchmarks.

    CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3.5-4B --language-model-only --max-model-len 32768 \\
        --enable-auto-tool-choice --tool-call-parser qwen3_coder --default-chat-template-kwargs '{"enable_thinking": false}' \\
        --weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -c "import v1_rl_train; v1_rl_train.main()" --episodes runs/v1/gen/A/*/episodes.jsonl --model Qwen/Qwen3.5-4B --out ckpt/grpo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import functools
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.chat_template_utils import parse_response
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop, Rollout

if __package__:
    from .v1_cli import load_stage
    from .v1_envs import load_config, multistep_root
    from .v1_rl import blueprints_of, mixed_rows, play, prompt_rows, slice_reward
    from .v1_sft import prepared
    from .v1_train import LORA_TARGETS
else:
    from v1_cli import load_stage
    from v1_envs import load_config, multistep_root
    from v1_rl import blueprints_of, mixed_rows, play, prompt_rows, slice_reward
    from v1_sft import prepared
    from v1_train import LORA_TARGETS

logger = logging.getLogger(__name__)


class RetireSolved:
    """A prompt whose whole group scored 1.0 is not sampled again (FireFly: "permanently removed"): TRL already leaves such a group out of the loss,
    but would keep spending rollouts on it. Keyed on the prompt's content (a slice id or a blueprint id), so repeated lines of one prompt retire
    together. `retire_solved=False` keeps the old behaviour."""

    def __init__(self, *, retire_solved=True, **loop_kwargs):
        super().__init__(**loop_kwargs)
        self._retire_solved, self._retired = retire_solved, set()

    def compute_advantages(self, group):
        advantages = super().compute_advantages(group)
        rewards = np.asarray(group.rewards, dtype=float)
        solved = bool(len(rewards)) and not np.isnan(rewards).any() and bool((rewards >= 1.0).all())
        if self._retire_solved and solved:
            self._retired.add(group.prompts[0][0]["content"])
        self._rates["v1/retired_groups_frac"][0] += int(solved)
        self._rates["v1/retired_groups_frac"][1] += 1
        return advantages

    def filter_prompt(self, row_index, row, epoch):
        return row["prompt"][0]["content"] not in self._retired


class V1RolloutLoop(RetireSolved, AsyncRolloutLoop):
    """One rollout = one blueprint played turn by turn; every model call is a sampling request of the vLLM server and a TurnRecord of the rollout."""

    def __init__(self, *, episodes, max_context_chars, token_limit, penalise=False, **loop_kwargs):
        super().__init__(**loop_kwargs)
        self._episodes, self._max_context_chars, self._token_limit, self._penalise = episodes, max_context_chars, token_limit, penalise

    async def setup(self):
        await super().setup()
        config = load_config()
        self._root, self._probes = multistep_root(config), load_stage(config, "probe")
        self._blueprints = blueprints_of(self._episodes)
        self._players = ThreadPoolExecutor(max_workers=self.config.max_concurrent_rollouts, thread_name_prefix="v1-play")

    async def close(self):
        self._players.shutdown(wait=False)
        await super().close()

    async def generate_one(self, prompt, tools, group_id=0):
        loop, turns = asyncio.get_running_loop(), []

        def chat(messages, tools, **options):
            """The model, as v1_acceptance.rollout calls it (in a player thread): render the conversation, sample on the server, parse the reply."""
            prompt_ids = self.tokenizer.apply_chat_template(prepared(messages), return_dict=False, add_generation_prompt=True, tools=tools or None,
                                                            chat_template=self.chat_template, **self.chat_template_kwargs)
            if len(prompt_ids) + self.config.max_completion_length > self._token_limit:
                return {"content": ""}      # no room left for a reply (the tool schemas count): the turn ends unanswered, as at the context cap
            turn = asyncio.run_coroutine_threadsafe(self.generate_one_turn(prompt_ids), loop).result()
            turns.append(turn)
            return parse_response(self.tokenizer, turn.output_ids, prefix=prompt_ids, tools=tools)

        started = time.monotonic()
        try:
            episode, _, reward = await loop.run_in_executor(self._players, functools.partial(
                play, chat, self._root, self._probes, self._blueprints[prompt[0]["content"]], self._max_context_chars, self._penalise))
        except Exception:
            # one broken rollout must not end a run of hours: it counts as unscorable (no reward, no training row), is logged, and TRL stops the
            # run itself when whole groups keep being dropped
            logger.exception("rollout of blueprint %s failed", prompt[0]["content"])
            self._rates["v1/rollout_error_frac"][0] += 1
            self._rates["v1/rollout_error_frac"][1] += 1
            return Rollout([], [], [], reward=None)
        self._rates["v1/rollout_error_frac"][1] += 1
        self._rates["v1/episode_s"][0] += time.monotonic() - started
        self._rates["v1/episode_s"][1] += 1
        calls = episode["calls"]
        completion = [m for session in episode["sessions"] for m in session["messages"] if m["role"] != "user"]
        return Rollout(completion, [t for turn in turns for t in turn.output_ids], turns, len(calls), sum(1 for c in calls if not c["result"].get("ok")), reward)


class KLAnchor:
    """Adds `kl_beta` x KL(policy || base) to the GRPO loss, so the policy cannot drift far from the model it started from (AsyncGRPO has no
    reference model). The base is the same weights with the LoRA adapter switched off, so no second model is held in memory. The policy's
    log-probabilities are the ones the GRPO loss itself computed (captured from its forward call); the base's come from one more forward pass
    without gradients. Per-token estimator k3 = exp(r) - r - 1 with r = log p_base - log p_policy (unbiased, never negative, as in GRPO),
    normalised like the policy loss (by the trained tokens of the step)."""

    kl_beta = 0.0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not self.kl_beta:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        captured = {}

        def forward(**kwargs):
            captured["kwargs"], captured["outputs"] = kwargs, model(**kwargs)
            return captured["outputs"]

        loss = super().compute_loss(forward, inputs, return_outputs, num_items_in_batch)
        token_index = inputs["token_index"][inputs["token_index"] >= 0]
        policy = captured["outputs"].log_probs.flatten()[token_index]
        with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
            base = model(**captured["kwargs"]).log_probs.flatten()[token_index]
        ratio = base - policy
        kl = torch.exp(ratio) - ratio - 1
        if num_items_in_batch is None:
            num_items_in_batch = inputs["global_n_tokens"][0]
        normalizer = num_items_in_batch.clamp(min=1.0) / self.accelerator.num_processes
        self._metrics["train"]["kl"].append(kl.detach().mean().item())
        return loss + self.kl_beta * kl.sum() / normalizer


class V1AsyncGRPOTrainer(KLAnchor, AsyncGRPOTrainer):
    loop_cls = V1RolloutLoop


class V1SliceLoop(RetireSolved, AsyncRolloutLoop):
    """Slice-level GRPO: a rollout is one reply to the conversation of a slice (v1_rl.slices_of), scored against the reference message."""

    def __init__(self, *, slices, text_reward="strict", **loop_kwargs):
        super().__init__(**loop_kwargs)
        self._slices_path = slices
        self._text_reward = text_reward

    async def setup(self):
        await super().setup()
        self._slices = {}
        with open(self._slices_path) as f:
            for line in f:
                piece = json.loads(line)
                self._slices[piece["id"]] = piece

    async def generate_one(self, prompt, tools, group_id=0):
        piece = self._slices[prompt[0]["content"]]
        prompt_ids = self.tokenizer.apply_chat_template(prepared(piece["messages"]), return_dict=False, add_generation_prompt=True,
                                                        tools=piece["tools"] or None, chat_template=self.chat_template, **self.chat_template_kwargs)
        turn = await self.generate_one_turn(prompt_ids)
        reply = parse_response(self.tokenizer, turn.output_ids, prefix=prompt_ids, tools=piece["tools"])
        return Rollout([reply], list(turn.output_ids), [turn], len(reply.get("tool_calls") or []), 0, slice_reward(piece["reference"], reply, self._text_reward))


class V1SliceTrainer(KLAnchor, AsyncGRPOTrainer):
    loop_cls = V1SliceLoop


class V1MixedLoop(V1SliceLoop, V1RolloutLoop):
    """Slices and played tasks (memory, web search) in one run, each with its own reward: a slice's reply is matched to the reference message, a task is
    played to its end and scored by its verdict (was the fact stored, is the answer right). GRPO compares the answers to one prompt with each other
    only, so the two scales never meet (Agent-World mixes two reward types the same way).

    The loss is a mean over tokens, and a played task writes 10 to 20 times the tokens of a slice's reply; left alone, a fifth of the prompts would
    give most of the gradient. The advantages of a played group are scaled down by `reply_tokens` / its mean length, so a prompt weighs about
    the same whichever kind it is (the per-answer mean of the original GRPO objective)."""

    def __init__(self, *, reply_tokens=160, **loop_kwargs):
        super().__init__(**loop_kwargs)
        self._reply_tokens = reply_tokens

    async def generate_one(self, prompt, tools, group_id=0):
        kind = V1SliceLoop if prompt[0]["content"] in self._slices else V1RolloutLoop
        return await kind.generate_one(self, prompt, tools, group_id)

    def compute_advantages(self, group):
        advantages, name = super().compute_advantages(group), group.prompts[0][0]["content"]
        if name in self._slices:
            return advantages
        family, rewards = self._blueprints[name]["family"], [r for r in group.rewards if not np.isnan(r)]
        self._rates[f"v1/{family}_reward"][0] += float(sum(rewards))
        self._rates[f"v1/{family}_reward"][1] += len(rewards)
        length = np.mean([len(ids) for ids in group.completions_ids])
        return advantages * min(1.0, self._reply_tokens / max(length, 1.0))


class V1MixedTrainer(KLAnchor, AsyncGRPOTrainer):
    loop_cls = V1MixedLoop


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", nargs="+", help="episodes.jsonl files of accepted runs (the blueprints to play)")
    parser.add_argument("--slices", help="slice file (scripts/rl_slices.py): slice-level GRPO instead of whole episodes; with --episodes too, a mixed run")
    parser.add_argument("--played-share", type=float, default=0.2, help="mixed run: share of the prompts that are played tasks (memory, web search)")
    parser.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step; raise it so a step holds several groups")
    parser.add_argument("--model", required=True, help="the base model or an SFT checkpoint saved with the checkpoint's own layout")
    parser.add_argument("--out", required=True)
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--completion-tokens", type=int, default=4096, help="per model call (one turn step), not per episode")
    parser.add_argument("--token-budget", type=int, default=16384, help="tokens of one training row; an episode that outgrows it ends at its context cap")
    parser.add_argument("--concurrency", type=int, default=16, help="rollouts played at once; each one opens its own env worlds in memory")
    parser.add_argument("--steps", type=int, default=-1)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", help="a checkpoint folder of the same run to go on from, up to --steps: weights, prompt position and, if kept, the optimizer")
    parser.add_argument("--text-reward", choices=["strict", "original"], default="strict",
                        help="slices: how a reply without calls is scored when the reference has none; original = S-GRPO 1 (full credit for any such reply)")
    parser.add_argument("--penalise", action="store_true", help="subtract v1_rl.call_penalty (extra and repeated calls) from the reward")
    parser.add_argument("--save-steps", type=int, default=25, help="checkpoint interval; the last checkpoint is often not the best, so evaluate several")
    parser.add_argument("--keep-solved", action="store_true", default=os.environ.get("KEEP_SOLVED") == "1",
                        help="keep sampling prompts whose whole group scored 1.0 (default: retire them); KEEP_SOLVED=1 sets it, for the unfiltered reference runs")
    parser.add_argument("--kl", type=float, default=0.0, help="weight of KL(policy || base model) added to the loss (LoRA only: the base is the adapter switched off); 0 = none, as before")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], help="weights of the trainer; default bfloat16 for LoRA (the adapter itself is float32), float32 for full fine-tuning")
    options = parser.parse_args(argv)
    from datasets import Dataset
    from peft import LoraConfig

    if not options.slices and not options.episodes:
        parser.error("give --slices, --episodes, or both")
    if options.slices:
        with open(options.slices) as f:
            rows = [{"prompt": [{"role": "user", "content": json.loads(line)["id"]}]} for line in f]
        if options.episodes:
            played = [{"prompt": row["prompt"]} for row in prompt_rows(blueprints_of(options.episodes), ("memory", "web_search"))]
            slices = len(rows)
            rows = mixed_rows(rows, played, options.played_share)
            print(f"mixed run: {slices} slices + {len(played)} played tasks, repeated to {len(rows) - slices} rows ({1 - slices / len(rows):.0%})", flush=True)
    else:
        rows = prompt_rows(blueprints_of(options.episodes))
    config = AsyncGRPOConfig(
        output_dir=options.out, learning_rate=options.lr or (5e-6 if options.mode == "lora" else 1e-6), num_generations=options.generations, max_concurrent_rollouts=options.concurrency,
        max_completion_length=options.completion_tokens, token_budget=options.token_budget, chat_template_kwargs={"enable_thinking": False},
        vllm_server_base_url=options.server, temperature=1.0, epsilon_high=0.28, max_steps=options.steps, gradient_accumulation_steps=options.grad_accum, dtype=options.dtype or ("bfloat16" if options.mode == "lora" else "float32"), bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="steps", save_steps=options.save_steps, report_to=[], seed=options.seed)
    trainer_cls = V1MixedTrainer if options.slices and options.episodes else V1SliceTrainer if options.slices else V1AsyncGRPOTrainer
    if options.kl and options.mode != "lora":
        parser.error("--kl needs --mode lora (the base model is the LoRA adapter switched off)")
    trainer_cls.kl_beta = options.kl
    slice_kwargs = {"slices": str(Path(options.slices).resolve()), "text_reward": options.text_reward} if options.slices else {}
    play_kwargs = {"episodes": [str(Path(p).resolve()) for p in options.episodes], "max_context_chars": 3 * options.token_budget, "token_limit": options.token_budget, "penalise": options.penalise} if options.episodes else {}
    trainer_cls._rollout_loop_kwargs = slice_kwargs | play_kwargs | {"retire_solved": not options.keep_solved}
    peft = LoraConfig(r=options.rank, lora_alpha=2 * options.rank, target_modules=LORA_TARGETS, task_type="CAUSAL_LM") if options.mode == "lora" else None
    trainer = trainer_cls(model=options.model, args=config, train_dataset=Dataset.from_list(rows).shuffle(seed=options.seed), peft_config=peft)
    trainer.train(resume_from_checkpoint=options.resume)
    trainer.save_model(options.out)


if __name__ == "__main__":
    main()
