"""Instruct-mode SFT of Qwen3.5 dense (4B, 9B) on the rows of v1_sft: LoRA or full fine-tuning, one sequence per step.

The loss is taken only at the supervised positions (the assistant tokens): the language model runs over the whole row, but the
248k-word output head is applied to those positions alone, in chunks. A 16k-token row then needs no full-vocabulary logits.
The model is loaded as Qwen3_5ForConditionalGeneration (the layout of the checkpoint, so a saved model loads in vLLM unchanged);
the vision tower stays frozen.

    python src/v1_train.py train --data data/sft_16k --out ckpt/sft --size 4B --mode lora
    python src/v1_train.py merge --adapter ckpt/sft --out ckpt/sft_merged --size 4B
"""

from __future__ import annotations

import argparse
from pathlib import Path

# every projection of the language model, the DeltaNet and attention layers alike; in_proj_a and in_proj_b (the DeltaNet decay and gate) stay frozen,
# adapting them perturbs the state dynamics that long multi-turn tool use relies on
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))"
# the same without the DeltaNet projections: only the 8 attention layers and the MLPs are adapted, the recurrent layers stay as pretrained
LORA_TARGETS_FROZEN_DELTANET = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
CHUNK = 1024
DEFAULTS = {"lora": {"lr": 1e-4, "weight_decay": 0.0}, "full": {"lr": 1e-5, "weight_decay": 0.1}}


def model_id(size):
    return f"Qwen/Qwen3.5-{size}"


def supervised_loss(core, input_ids, labels, num_items=None, objective="ce", old_logp=None, clip=0.28, clipped=None):
    """Summed loss over the supervised positions divided by `num_items` (their number when not given). objective "ce": cross-entropy.
    "dft": Dynamic Fine-Tuning (Wu et al., ICLR 2026, arXiv 2508.05629): each token's cross-entropy is weighted by its own probability (no gradient
    through the weight), so the few tokens the model finds unlikely (for us the call-or-answer token after a tool result) no longer dominate the
    gradient.
    "psft": Proximal SFT (Zhu et al., ICLR 2026, arXiv 2508.17784): the loss is -min(r, clip(r, 1-eps, 1+eps)) per token with r = p / p_old, so a token
    whose probability already rose by more than 1+eps since the old snapshot gets no more gradient; `old_logp` holds the snapshot's log-probabilities of
    the supervised tokens, in order; `clipped`, a two-item list, gets [tokens clipped, tokens seen] added."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    hidden = core.model(input_ids=input_ids).last_hidden_state[0]
    targets = labels[0, 1:]
    positions = (targets != -100).nonzero().squeeze(-1)
    hidden, targets = hidden[positions], targets[positions]

    def chunk_loss(h, y, old):
        token_loss = F.cross_entropy(core.lm_head(h).float(), y, reduction="none")
        if objective == "dft":
            token_loss = token_loss * torch.exp(-token_loss).detach()
        elif objective == "psft":
            ratio = torch.exp(-token_loss - old)
            if clipped is not None:
                clipped[0] += int((ratio > 1 + clip).sum())
                clipped[1] += ratio.numel()
            token_loss = -torch.where(ratio > 1 + clip, torch.full_like(ratio, 1 + clip), ratio)
        return token_loss.sum()

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, len(targets), CHUNK):
        old = old_logp[start:start + CHUNK] if old_logp is not None else None
        total = total + checkpoint(chunk_loss, hidden[start:start + CHUNK], targets[start:start + CHUNK], old, use_reentrant=False)
    return total / (num_items if num_items is not None else max(len(targets), 1))


def collate(features):
    import torch

    assert len(features) == 1, "one row per step: the loss needs the positions of a single sequence"
    return {"input_ids": torch.tensor([features[0]["input_ids"]]), "labels": torch.tensor([features[0]["labels"]])}


def trainer_class():
    from transformers import Trainer

    class SupervisedLossTrainer(Trainer):
        # loss_norm "token" (default): the summed token loss of each row is divided by the number of supervised tokens of the whole accumulated
        # batch, so every supervised token weighs the same (the mean the DFT and PSFT papers use). The Trainer counts those tokens and passes them as
        # `num_items_in_batch` only when it believes the model takes loss kwargs; Qwen3.5 says it does not, so this is set after __init__.
        # loss_norm "row_old": the runs before 2026-12-25. Each row's loss is its own token mean and the Trainer divides by the accumulation
        # steps, so every row weighs the same whatever its length (a short single-turn row counts as much as a long conversation).
        objective = "ce"
        refresh = 4  # PSFT: optimizer steps between snapshots of the old policy (the paper's best interval); 0 keeps the starting model for the whole run
        _old = None
        _clipped = None

        def __init__(self, *args, loss_norm="token", **kwargs):
            super().__init__(*args, **kwargs)
            assert loss_norm in ("token", "row_old"), loss_norm
            self.loss_norm = loss_norm
            self.model_accepts_loss_kwargs = loss_norm == "token"

        def old_logp(self, model, core, inputs):
            """Log-probabilities of the supervised tokens under the old snapshot. LoRA: the trainable (adapter) weights are swapped for the
            snapshot for one forward pass without gradient, then put back. Full fine-tuning: the old policy is a frozen bf16 copy of the model
            (the DeltaNet decay and gated norms in float32, as served), refreshed in place; swapping would hold two float32 copies of every weight."""
            import torch

            if not hasattr(self.accelerator.unwrap_model(model), "peft_config"):
                return self.old_logp_full(core, inputs)
            trainable = [p for p in model.parameters() if p.requires_grad]
            if self._old is None or self.refresh and self.state.global_step >= self._old[0] + self.refresh:
                self._old = (self.state.global_step, [p.detach().clone() for p in trainable])
            current = [p.detach().clone() for p in trainable]
            with torch.no_grad():
                for p, o in zip(trainable, self._old[1]):
                    p.copy_(o)
                hidden = core.model(input_ids=inputs["input_ids"]).last_hidden_state[0]
                targets = inputs["labels"][0, 1:]
                positions = (targets != -100).nonzero().squeeze(-1)
                hidden, targets = hidden[positions], targets[positions]
                out = torch.cat([-torch.nn.functional.cross_entropy(core.lm_head(hidden[i:i + CHUNK]).float(), targets[i:i + CHUNK], reduction="none")
                                 for i in range(0, len(targets), CHUNK)])
                for p, c in zip(trainable, current):
                    p.copy_(c)
            return out

        def old_logp_full(self, core, inputs):
            import copy

            import torch

            if self._old is None or self.refresh and self.state.global_step >= self._old[0] + self.refresh:
                if self._old is None:
                    old = copy.deepcopy(core).to(torch.bfloat16).eval().requires_grad_(False)
                    for name, p in old.named_parameters():
                        if name.endswith("A_log") or name.endswith("linear_attn.norm.weight"):
                            p.data = p.data.float()
                else:
                    old = self._old[1]
                with torch.no_grad():
                    for p_old, p in zip(old.parameters(), core.parameters()):
                        p_old.copy_(p)
                self._old = (self.state.global_step, old)
            old = self._old[1]
            with torch.no_grad():
                hidden = old.model(input_ids=inputs["input_ids"]).last_hidden_state[0]
                targets = inputs["labels"][0, 1:]
                positions = (targets != -100).nonzero().squeeze(-1)
                hidden, targets = hidden[positions], targets[positions]
                return torch.cat([-torch.nn.functional.cross_entropy(old.lm_head(hidden[i:i + CHUNK]).float(), targets[i:i + CHUNK], reduction="none")
                                  for i in range(0, len(targets), CHUNK)])

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            core = self.accelerator.unwrap_model(model)
            if hasattr(core, "peft_config"):
                return self.supervised(model, core.get_base_model(), inputs, return_outputs, num_items_in_batch)
            # `bf16=True` wraps only the forward of the outer model, and the loss calls the language model inside it: without this context the float32
            # master weights compute in float32, where attention has no flash kernel and builds the length x length table (218 GiB for 60k tokens)
            with self.accelerator.autocast():
                return self.supervised(model, core, inputs, return_outputs, num_items_in_batch)

        def supervised(self, model, core, inputs, return_outputs, num_items_in_batch):
            old = self.old_logp(model, core, inputs) if self.objective == "psft" else None
            if self.objective == "psft" and self._clipped is None:
                self._clipped = [0, 0]
            count = num_items_in_batch if self.loss_norm == "token" else None
            loss = supervised_loss(core, inputs["input_ids"], inputs["labels"], count, self.objective, old, clipped=self._clipped)
            if count is not None and self.args.average_tokens_across_devices and self.accelerator.num_processes > 1:
                loss = loss * self.accelerator.num_processes      # the count is summed over the processes and DDP averages the gradients
            return (loss, None) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            # PSFT: share of supervised tokens whose ratio was clipped since the last log; near 0 means the run is plain cross-entropy
            if self._clipped and self._clipped[1]:
                logs["clip_frac"] = round(self._clipped[0] / self._clipped[1], 4)
                self._clipped = [0, 0]
            super().log(logs, *args, **kwargs)

    return SupervisedLossTrainer


def source_dir(source):
    """The folder of a model: a local checkpoint as it is, a hub id through the cache."""
    from huggingface_hub import snapshot_download
    return Path(source) if Path(source).is_dir() else Path(snapshot_download(source))


def load_model(size, dtype, source=None):
    """The checkpoint's model (`source`: a hub id or a local checkpoint such as a merged warm-up; default the base of `size`). Loading in bf16 rounds
    the DeltaNet decay (A_log) and the gated norms, which the checkpoint, and so vLLM, keeps in float32; their float32 values are put back, so the
    model trained is the one that is served."""
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText

    source = source or model_id(size)
    model = AutoModelForImageTextToText.from_pretrained(source, dtype=getattr(torch, dtype))
    parameters = dict(model.named_parameters())
    wanted = {name for name in parameters if name.endswith("A_log") or name.endswith("linear_attn.norm.weight")}
    for shard in source_dir(source).glob("*.safetensors"):
        with safe_open(shard, "pt") as f:
            for name in wanted & set(f.keys()):
                parameters[name].data = f.get_tensor(name).to(parameters[name].device)
    return model


def train(options):
    import torch
    from datasets import load_from_disk
    from peft import LoraConfig, get_peft_model
    from transformers import TrainingArguments

    defaults = DEFAULTS[options.mode]
    model = load_model(options.size, options.dtype or ("bfloat16" if options.mode == "lora" else "float32"), options.source)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = "visual" not in name
    if options.mode == "lora":
        model = get_peft_model(model, LoraConfig(r=options.rank, lora_alpha=2 * options.rank, lora_dropout=0.0, target_modules=LORA_TARGETS_FROZEN_DELTANET if options.freeze_deltanet else LORA_TARGETS, task_type="CAUSAL_LM"))
        model.enable_input_require_grads()
        model.print_trainable_parameters()
    callbacks = [epoch_checkpoints(options.out, options.source or model_id(options.size))] if options.mode == "full" and not options.probe else []
    arguments = TrainingArguments(
        output_dir=options.out, bf16=True, per_device_train_batch_size=1, gradient_accumulation_steps=1 if options.probe else options.grad_accum,
        num_train_epochs=options.epochs, learning_rate=options.lr or defaults["lr"], weight_decay=defaults["weight_decay"],
        lr_scheduler_type="cosine", warmup_steps=0.05, max_grad_norm=1.0, optim="adamw_torch_fused", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_strategy="epoch" if options.mode == "lora" else "no", save_only_model=True,
        remove_unused_columns=False, dataloader_num_workers=0, report_to=[], seed=options.seed, max_steps=2 if options.probe else options.max_steps)
    dataset = rows_within(load_from_disk(options.data), options.max_tokens, options.probe)
    trainer = trainer_class()(model=model, args=arguments, train_dataset=dataset, data_collator=collate, callbacks=callbacks, loss_norm=options.loss_norm)
    trainer.objective = options.objective
    trainer.refresh = options.psft_refresh
    trainer.train()
    if options.mode == "lora" and not options.probe:
        trainer.save_model(options.out)
    print(f"{'probe passed, nothing saved' if options.probe else 'saved'} -> {options.out} (peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")


def rows_within(dataset, max_tokens=None, probe=False):
    """The rows of at most `max_tokens` tokens; for a memory probe only the longest of them, twice (the second step holds the optimizer state too)."""
    lengths = [len(ids) for ids in dataset["input_ids"]] if max_tokens or probe else []
    kept = [i for i, n in enumerate(lengths) if not max_tokens or n <= max_tokens]
    if probe:
        longest = max(kept, key=lengths.__getitem__)
        print(f"memory probe: one row of {lengths[longest]} tokens")
        return dataset.select([longest, longest])
    if max_tokens:
        print(f"{len(lengths) - len(kept)} of {len(lengths)} rows are over {max_tokens} tokens and left out")
        return dataset.select(kept)
    return dataset


def epoch_checkpoints(out, source):
    """Full fine-tuning: at the end of each epoch, <out>/epoch-<k> is written from the live weights in the base's own layout and dtypes
    (write_like_base), a folder vLLM serves as it is. EnvFactory starts RL from the epoch-1 checkpoint, so every epoch is kept."""
    from transformers import TrainerCallback

    class EpochCheckpoints(TrainerCallback):
        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            folder = Path(out) / f"epoch-{max(1, round(state.epoch))}"      # a test run stopped by --max-steps inside epoch 1 writes epoch-1
            replaced, total = write_like_base(source, folder, {name: p.detach() for name, p in model.named_parameters() if p.requires_grad})
            print(f"epoch {state.epoch:g} -> {folder} ({replaced} trained tensors of {total})", flush=True)

    return EpochCheckpoints()


def merge(options):
    """The adapter folded into the base weights, saved as the checkpoint itself: every tensor the adapter does not touch is copied from the base files as it is
    (the DeltaNet decay and the norms are float32 there, which loading in bf16 would round, and transformers does not load the multi-token-prediction heads),
    only the adapted projections are replaced by their merged values, and the config, tokenizer and processor files are the base's own. vLLM then serves it
    like the original."""
    import json
    import re

    from peft import PeftModel

    # the adapter goes onto the model it was trained on (a merged warm-up for SFT -> GRPO runs), not always onto the base of `size`
    source = json.loads((Path(options.adapter) / "adapter_config.json").read_text()).get("base_model_name_or_path") or model_id(options.size)
    base = source_dir(source)
    merged = PeftModel.from_pretrained(load_model(options.size, "bfloat16", source), options.adapter).merge_and_unload(safe_merge=True).state_dict()
    adapted = re.compile(LORA_TARGETS + r"\.weight")
    replaced, total = write_like_base(source, options.out, {name: tensor for name, tensor in merged.items() if adapted.fullmatch(name)})
    print(f"merged -> {options.out} ({replaced} adapted tensors of {total})")


def write_like_base(source, out, trained):
    """A checkpoint in the layout of `source` with the `trained` tensors put in: every tensor keeps the dtype the base files give it (the DeltaNet
    decay and the norms stay float32, as vLLM keeps them), tensors not in `trained` (the multi-token-prediction heads, which transformers does not
    load) are copied as they are, and the config, tokenizer and processor files are the base's own, so vLLM serves it like the original.
    Returns (tensors replaced, tensors written)."""
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    base = source_dir(source)
    tensors = {}
    for shard in sorted(base.glob("*.safetensors")):
        with safe_open(shard, "pt") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                tensors[name] = trained[name].to(device="cpu", dtype=tensor.dtype).contiguous() if name in trained else tensor
    missing = sorted(set(trained) - set(tensors))
    if missing:      # a trained weight the base files do not name would be served as the old one
        raise ValueError(f"{len(missing)} trained tensors are not in {base}, e.g. {missing[:3]}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    for file in base.iterdir():
        if file.suffix != ".safetensors" and file.name != "model.safetensors.index.json":
            shutil.copy(file, out / file.name)
    return sum(1 for name in tensors if name in trained), len(tensors)


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--size", choices=["0.8B", "4B", "9B"], required=True, help="0.8B: local tests of the full fine-tuning path")
    t.add_argument("--source", help="the starting checkpoint (a hub id or a folder); default the base model of --size")
    t.add_argument("--mode", choices=["lora", "full"], default="lora")
    t.add_argument("--dtype", choices=["bfloat16", "float32"], help="weights in memory; default bfloat16 for LoRA, float32 (master weights, bf16 autocast) for full")
    t.add_argument("--epochs", type=float, default=3.0)
    t.add_argument("--lr", type=float)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--freeze-deltanet", action="store_true", help="LoRA on the attention layers and MLPs only, not on the DeltaNet projections")
    t.add_argument("--grad-accum", type=int, default=32)
    t.add_argument("--max-steps", type=int, default=-1)
    t.add_argument("--max-tokens", type=int, help="leave out rows longer than this")
    t.add_argument("--probe", action="store_true", help="two optimizer steps on the longest row, nothing saved: does it fit on the card?")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--loss-norm", choices=["token", "row_old"], default="token",
                   help="token: mean over every supervised token of the accumulated batch; row_old: each row's own mean, rows weighted equally (runs before 2026-12-25)")
    t.add_argument("--psft-refresh", type=int, default=4, help="psft: optimizer steps between old-policy snapshots; 0 keeps the starting model")
    t.add_argument("--objective", choices=["ce", "dft", "psft"], default="ce",
                   help="ce: cross-entropy; dft: probability-weighted cross-entropy (DFT); psft: clipped trust-region SFT (PSFT)")
    m = sub.add_parser("merge")
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--size", choices=["4B", "9B"], required=True)
    options = parser.parse_args(argv)
    {"train": train, "merge": merge}[options.command](options)


if __name__ == "__main__":
    main()
