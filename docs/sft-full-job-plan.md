# Full fine-tuning SFT jobs (2026-12-24; built: sauron/sft_full_unsolvable.yaml, sft_full_controls.yaml, sft_full_run.sh, sft_full_queue.py, APIGen-MT/scripts/sft_splits.py)

Goal: full-parameter SFT warm-ups of Qwen3.5-4B on our SFT rows, at the learning rates and objectives the papers we build on used, each scored the
same way as the GRPO job (BFCL v2 subset + validation/held-out play), so the best ones become starting weights for GRPO later. A separate Sauron
job (one 179 GB card, 48 h), next to the GRPO job; it does no GRPO itself.

## What the papers used (full-parameter SFT unless noted)

| Source | Model | LR | Epochs | Note |
|---|---|---|---|---|
| EnvScaler (08) | Qwen3-4B | 1e-6 | 3 | SFT then RL: BFCL v4 MT 25.4 -> 34.9 (SFT) -> 38.0 (+RL); RL alone 29.4. Our setting, closest evidence |
| EnvFactory (related) | Qwen3 | 1e-6 | 3 | RL started from the epoch-1 checkpoint, not the last |
| AgentScaler (07) | Qwen3-4B/8B/30B | 7e-6 | 3 | warm-up schedule |
| APIGen (related) | xLAM | 5e-6 | 4 | |
| ToolMind (related) | Qwen3-8B/14B | 5e-6 | - | 64k context |
| WebSailor-V2 (14) | - | 5e-6 | - | |
| DIVE (05) | Qwen3-8B | 1e-5 | 300 steps | cosine, warm-up 5%, weight decay 0.1 |
| Magnet (related) | Qwen2.5-Coder 7B/14B | 1e-5 (swept 1e-5, 5e-5) | 1 | "1 epoch works the best" |
| TOUCAN (related) | Qwen2.5 | 2e-5 | 2 | |
| DFT, arXiv 2508.05629 | Qwen2.5-Math, Llama (base models) | 5e-5 (2e-5 for Llama-8B) | - | LR ablation 2e-4/1e-4/5e-5/1e-5: DFT beat SFT at every LR; math, base models |
| PSFT, arXiv 2508.17784 | Qwen2.5-7B-Instruct, Llama3.1-8B-Instruct | PSFT 1e-6 (also 3e-6), SFT 2e-5 | 10 | eps 0.28; PSFT->RL beat SFT->RL (OOD 64.1 vs 59.9); RL lr 1e-6 |

Our own LoRA results (rl-sft-research.md §6, 994 rows, 1 epoch, lr 1e-5): CE 18.5, DFT 32.8, PSFT 16.8 (refresh 4) / 32.3 (refresh 0), base 34.8 on
the old 170-entry subset; DFT warm-up then GRPO (sd) 40.1, the best BFCL result so far. Full-parameter SFT has never been run here.

## The data: SFT and GRPO kept apart (user decision 2026-12-24)

`sft/rows.jsonl` has 28,378 rows: one per user turn (the conversation up to that turn, the loss on that turn's assistant messages), from 7,324
conversations, 62,917 supervised messages. 23,775 rows are the 5,515 train conversations whose 52,922 assistant messages are exactly the GRPO
single-reply prompts, so SFT on them overlaps GRPO completely; the papers keep the two apart (EnvFactory 1,622 SFT / 953 RL conversations of
the same 85 envs, AWM, EnvScaler, DIVE "a separate pool", Agent-World). The rest (1,809 conversations: memory, web search, single-turn,
abstention, Mem0) is never used by GRPO.

Splits (APIGen-MT/scripts/sft_splits.py, disjoint by conversation; every SFT side also gets the non-GRPO families):
- **unsolvable**: the base model answers all 52,922 prompts 8 times (strict reward); per env, the half of the conversations with the largest
  share of never-solved steps goes to SFT, the half GRPO can get a reward from goes to GRPO;
- **random**: half of each env and arm (the control for unsolvable);
- **families**: SFT only on the 1,809 non-GRPO conversations; GRPO keeps all 5,515.
Not built (user decision): an env split, and "hard messages only" (the loss only on never-solved steps), the shape that collapsed the
model on 2026-12-18 (rl-sft-research.md §9: P(call after a tool result) 0.01 -> 0.97); whole conversations keep the answer-or-call balance.

Size per epoch (user decision 2026-12-24: no token budget, the whole SFT side): measured 3.28 characters per token (300 random rows), so an
unsolvable or random SFT side (~2,770 train conversations + the 1,809 others) is ~280M tokens per epoch, the families split ~39M. Rows over
131,072 tokens (0.7%) are left out. At an assumed 20-40% of a B200's bf16 peak (not measured; each run records `train_hours`), one 280M-token
epoch is ~2.5-5 h.

## Runs: two one-card jobs, most important first (a job stops starting runs at its 44 h deadline; a resubmit continues)

Job `unsolvable` (sauron/sft_full_unsolvable.yaml): base pass rates on all 52,922 prompts first (a few hours), then:

| Name | Objective | LR | Epochs | Epochs scored | Training (est.) | Why |
|---|---|---|---|---|---|---|
| u_ce_1e6 | CE | 1e-6 | 3 | 1, 3 | 7-14 h | EnvScaler / EnvFactory: the recipe shown to help Qwen3-4B on BFCL before RL |
| u_dft_1e6 | DFT | 1e-6 | 3 | 1, 3 | 7-14 h | same LR: CE vs DFT; DFT was our best LoRA warm-up |
| u_psft_1e6 | PSFT (eps 0.28, old policy = the start) | 1e-6 | 2 | 1, 2 | 6-12 h | PSFT paper's LR; refresh 0, because refresh 4 never clipped here |
| u_ce_5e6 | CE | 5e-6 | 2 | 1, 2 | 5-10 h | APIGen / ToolMind / WebSailor-V2 / AgentScaler range |
| u_dft_5e6 | DFT | 5e-6 | 2 | 1, 2 | 5-10 h | DFT at the higher LR |
| u_ce_1e5 | CE | 1e-5 | 1 | 1 | 2.5-5 h | DIVE / Magnet (1 epoch best) |
| u_psft_3e6 | PSFT | 3e-6 | 2 | 2 | 6-12 h | PSFT paper's second LR |

Job `controls` (sauron/sft_full_controls.yaml), no pass rates needed:

| Name | Split | Objective | LR | Epochs | Epochs scored | Training (est.) |
|---|---|---|---|---|---|---|
| r_ce_1e6 | random | CE | 1e-6 | 3 | 1, 3 | 7-14 h |
| r_dft_1e6 | random | DFT | 1e-6 | 3 | 1, 3 | 7-14 h |
| f_ce_1e6 | families | CE | 1e-6 | 3 | 1, 3 | 1-2 h |
| f_dft_1e6 | families | DFT | 1e-6 | 3 | 1, 3 | 1-2 h |

Scoring: ~1-1.6 h per scored checkpoint (measured on the 3090). Neither job is likely to finish its list in one 48 h run; the order decides
what comes first. Every epoch checkpoint is kept (`runs/<name>/epoch-<k>`, ~8.8 GB, the base's layout and dtypes, servable by vLLM); unscored
epochs can be scored later. Each split's `grpo_slice_ids.txt` / `grpo_conversations.txt` is the GRPO side for GRPO from these weights; the random
split is the one the 48 h GRPO job (v3) uses, so its GRPO side is the same.

All runs: seed 300; AdamW, cosine, warm-up 5%, weight decay 0.1, 32 rows per optimizer step; fp32 master weights, bf16 autocast; gradient
checkpointing; the chunked loss (no full-vocabulary logits).

## Code

- `APIGen-MT/src/v1_train.py`: full mode writes `<out>/epoch-<k>` after every epoch through `write_like_base` (shared with `merge`): the base's
  tensor dtypes (the DeltaNet decay and gated norms stay float32), the multi-token-prediction heads copied, the base's config, tokenizer and
  processor files; a trained tensor the base does not name is an error. Before, full mode saved no tokenizer files and cast everything to bf16.
  `--size 0.8B` and `--source` for local tests. The LoRA path is unchanged.
- `APIGen-MT/scripts/sft_splits.py`: the splits (without `--rates`: random and families only).
- `sauron/sft_full_queue.py` (SFT_JOB = unsolvable | controls), `sft_full_run.sh` (the GRPO job's setup, plus `ninja` in `.venv-rl` on PATH:
  vLLM's engine runs it at start-up), `sft_full_unsolvable.yaml`, `sft_full_controls.yaml`.
- Scoring is the GRPO job's own (`train_queue.py --score-one`), so both fill the same table.

## Tests

- Unit: `tests/unit/test_v1_train.py` (the checkpoint writer), `tests/unit/test_sft_splits.py` (disjoint sides, hardest half per env, random half
  per env and arm, the same random split every build, no unsolvable split without rates).
- Local smoke on the 3090 with Qwen3.5-0.8B (`scripts/local_train/sft_full_smoke.py`): pass rates, splits, CE / DFT (2 epochs) / PSFT full
  fine-tuning, epoch checkpoints, the GRPO job's scoring of each, a resume that redoes nothing.

## Open points

- **Time:** see the estimates above; each run records `train_hours`, so the next submission can be sized from measured speed.
- **Disk on the cluster:** every epoch is kept, ~8.8 GB each: job unsolvable up to 15 epochs (~130 GB), job controls 12 (~105 GB).
- **Next to the GRPO job:** the setup scripts are the GRPO job's (no-ops once its venvs exist); submit after that job has passed its setup.
- **RFT warm-up** (the base model's own successful plays) is a GRPO-job run (`rft`, now on the random split's SFT side), not in these jobs.
