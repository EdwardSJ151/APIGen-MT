# Training runbook: SFT and GRPO on the generated episodes (Qwen3.5 dense 4B and 9B)

Written 2026-12-18 from the local tests; the decisions and their reasons are in `decision-log.md`, section J. Every command below was run, except those marked *not run*.

## Environment

`.venv-rl` in the env repo (python 3.12): vllm 0.31.0, trl 1.20.0 (`trl[vllm]`), peft, accelerate, datasets, flash-linear-attention, pytest, plus `sauron/requirements/gen.txt`
without six pins that vLLM needs other versions of (huggingface_hub, hf-xet, setuptools, numpy, fsspec, regex). It runs the generator code, the trainer, the vLLM
servers and the BFCL harness client side. Offline runs: `HF_HOME=<env repo>/.hf_cache HF_HUB_OFFLINE=1`.

## SFT (instruct mode)

1. Rows: `python src/v1_export.py --in <run folder> --decontam` writes `sft.jsonl` (one row per supervised turn: messages, tools, indices to train on).
2. Tokens and labels: `python src/v1_sft.py build --rows <sft.jsonl ...> --out <dataset dir> --max-tokens 16384`. The report counts dropped rows (`too_long`,
   `prefix_mismatch`, `render_error`); `prefix_mismatch` and `render_error` should be 0.
3. Train: `python src/v1_train.py train --data <dataset dir> --out <ckpt> --size 4B --mode lora --epochs 1 --grad-accum 8` (full: `--mode full`, lr 1e-5, fp32 master
   weights). One row per step, so the batch is `--grad-accum` rows. Set `PYTHONUNBUFFERED=1` to see the loss lines as they come.
4. Merge (LoRA): `python src/v1_train.py merge --adapter <ckpt> --out <merged> --size 4B` (CPU, a few minutes). The merged folder is the base checkpoint with only the
   200 adapted projections replaced; vLLM serves it like the original.

Local limits (RTX 4060 Ti, 16 GiB): LoRA at 16k tokens runs out of memory, 12k fits (14.7 GiB peak, about 30 s per row); the local runs use rows up to 10k tokens.

## Evaluation on a subset of BFCL v4 multi-turn

`MODEL=<hub id or merged folder> TAG=<name> GPU=1 N=50 N_LONG=20 bash scripts/eval_bfcl_subset.sh` serves the model in instruct mode with online fp8, scores the same
entries for every model (seeded), and prints one accuracy per category. Results: `runs/bfcl_subset/<TAG>/`.

## GRPO (AsyncGRPO)

`src/v1_rl_train.py`; the reward is the acceptance verdict of the blueprint (`src/v1_rl.py`). Sampler (vLLM) and trainer need different GPUs. Local smoke test with
the 0.8B model: `scripts/grpo_local.sh` (see the section of results in `decision-log.md`).

## Sources behind the choices (read 2026-12-18)

- TRL AsyncGRPO: https://huggingface.co/docs/trl/async_grpo_trainer (separate vLLM server, no colocate mode, LoRA adapter sync, `loop_cls` / `generate_one` / `Rollout.reward`, FlashAttention-3 from the Hub on non-Blackwell cards, FlashAttention-4 on Blackwell).
- Unsloth on Qwen3.5 fine-tuning (bf16 LoRA, not 4-bit): https://unsloth.ai/docs/models/qwen3.5/fine-tune
- vLLM cannot load a text-only Qwen3.5 checkpoint: https://github.com/vllm-project/vllm/issues/36275
- Qwen3.5 training and template problems in other frameworks (reasoning dropped on tool-call turns, assistant-only loss blocked for the vision-language class, loss masks that supervise only the last turn): https://github.com/modelscope/ms-swift/issues/10255, https://github.com/modelscope/ms-swift/issues/9234, https://github.com/huggingface/trl/issues/8071, https://github.com/sgl-project/SpecForge/issues/912
- vLLM `qwen3` reasoning parser can return the whole reply as reasoning when `enable_thinking` is not in the request: https://github.com/vllm-project/vllm/issues/53284 (checked: with the server-side default and no parser the instruct runs return calls and text correctly).
- Loops after SFT, loop guards and metrics, RL reducing repeated calls: https://github.com/marin-community/marin/issues/12264 (the numbers there are the issue's, not ours). A post reporting 92% loops for SFT, 47% for SFT then RL and none for RL alone (https://x.com/VikParuchuri/status/2107198657132953661) was found by search but could not be opened here: treat its numbers as unverified.
- GRPO recipes for multi-turn tool use and their hyperparameters: `docs/prior-work/` (PROVE, Grafting and Fathoming, FireFly, LoopTool, EnvScaler, DIVE, ToolACE).
