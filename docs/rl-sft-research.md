# RL and SFT for multi-turn tool use: what others do, and what to try (started 2026-12-18)

Working file. Every claim names its source; numbers from papers are theirs, not ours. Our own results are in `decision-log.md` (sections J, K, L). Paper list with what each source shows: `training-references.md`.

## 0. Where we are (our facts)

- Qwen3.5-4B, instruct mode, BFCL v4 multi-turn subset (50 base / 50 miss_func / 50 miss_param; 20 long context). Base: 58 / 8 / 38 / 35.
- Local LoRA SFT on 380 to 500 rows hurt badly (best: 16 / 2 / 14 / 10): loops (same call repeated) and over-asking.
- 25 steps of AsyncGRPO on 90 blueprints (Jira, Zulip, Letta) gave 54 / 28 / 36 (miss_func +20 points), no loops. One seed.

## 1. Our prior-work notes (docs/prior-work), training side

| work | base model | method | key settings | what it reports |
|---|---|---|---|---|
| Grafting/Fathoming | Qwen3-4B-Instruct-2507 | GRPO on **trajectory slices** (context up to a call, target = that call), frontier selection | probe K=8 at T=1.0; keep 0 < pass < 7/8 plus 10% of p=0-but-well-formed; lr 2e-6 constant, batch 128, G=16, KL 0.001, 1 epoch/round, 2 rounds, ~87 updates | BFCL v4 MT 22.0 -> 36.5 (round 1) -> 39.7 (round 2); random-depth GRPO 21.7 (no gain); last-depth GRPO 24.3; frontier **SFT** 26.0. Reward: partial credit (format, name, keys, values, count, minus extra/invalid/duplicate calls), capped at 0.5 unless exact. Adding 300 refusal/clarification targets: miss_func +4.1 but base -5.7, long -5.8 |
| PROVE | Qwen3-4B-Instruct-2507 (+3) | GRPO on live MCP rollouts | lr 1e-6 (4B), batch 16, G=16, KL 0.01, 350 steps; reward = validity + coverage + **efficiency (penalise calls beyond 1.5x reference)** + name + args | BFCL MT 18.8 -> 29.0 (+15 miss_func); SFT on the same data 26.2 and **regressed tau2 below base on 3 of 4 models**; removing the efficiency term -4.0 to -6.6 |
| FireFly | Qwen3-4B-Thinking-2507 | GRPO, DAPO-style dynamic filtering | 8 rollouts, T=1.0, drop prompts solved 8/8, lr 1e-6, clip 0.2, KL 0.001, 300 steps, batch 16 | RL 41.5 vs SFT 35.9 (1 ep) / 38.5 (3 ep) vs base 28.1 |
| EnvScaler | Qwen3 1.7B/4B/8B (thinking) | SFT then Reinforce++ | SFT lr **1e-6**, 3 epochs, batch 256, only the last round supervised; RL lr 1e-6, KL 0.1, 64 tasks x 8 rollouts, 200 steps; reward = fraction of state checks passed | 4B BFCL MT 25.4 -> 34.9 (SFT) -> 38.0 (+RL); RL alone 29.4 |
| DIVE | Qwen3-8B | SFT then GRPO | SFT lr 1e-5, batch 64, 300 steps; GRPO lr 5e-6, batch 512, G=8, 100 steps, token-level loss, grad clip 1 | RL adds about +6 points over SFT on average |
| LoopTool | Qwen3-8B | pure GRPO, single-step samples, binary exact-match reward, **iterative data evolution incl. high-perplexity sample selection** | lr 1e-6, batch 128, 12 rollouts, clip 0.2/0.28, no KL, no entropy loss | BFCL v3 MT 31.3 -> 50.9 over 4 iterations; removing the high-PPL selection costs ~0.7 to 2.8 points |
| APIGen-MT | Llama/Qwen (xLAM-2) | filtered behaviour cloning, full FT | per-assistant-response split, assistant-only loss, joint with other function-calling data | BFCL v3 MT 75 (70B) |
| ToolACE(-MT) | Llama-3.1-8B | LoRA SFT | r16 a32 lr 1e-4 batch 48-64, 3 epochs | MT 14.4 (ToolACE) / 40.3 (ToolACE-MT) |

Observations from the table:
- Every RL recipe for a 4B uses **full fine-tuning at lr 1e-6 to 2e-6** with **group size 8 to 16**, and runs **100 to 350 steps**. Ours: LoRA, lr 2e-5, G=4, 25 steps.
- The two biggest BFCL-MT gains for a 4B (Fathoming +14.5, PROVE +10.2) come from **reward on the next call(s) of real trajectories** (Fathoming) or **dense partial-credit rewards with an efficiency penalty** (PROVE), and both select prompts by difficulty.
- SFT on teacher data hurt tau2 in PROVE and gave less than RL in FireFly and Fathoming; EnvScaler's SFT helped but at lr 1e-6 for 3 epochs (very gentle) and with a thinking model.

## 2. Outside sources (online)

Read in full by a fetch agent unless marked "search snippet". Numbers are the sources' own.

### 2.1 Fission-GRPO (arXiv 2601.15625, ACL 2026) — learning to recover from execution errors
- Qwen3 1.7B/4B/8B, verl, full FT (LoRA not stated), lr 1e-6 cosine, batch 8, **G=8**, prompt 12.8k, response 4k, T=0.95 top-k 50.
- Reward = 1/3[w_fmt R_fmt + w_corr R_corr + R_len]: binary format, correctness = 0.5 x (right number of calls) + 0.5 x token-F1 of matched arguments, Gaussian length term; format weight annealed down, correctness up.
- Fission: a failed rollout (format 0 or correctness < 1) becomes a new prompt [context; failed call; error feedback], from which the policy samples G' recovery rollouts with their own group advantage. Feedback = parser messages for format errors, else a short runtime-style error written by a Qwen3-32B "error simulator" (SFT'd on 2K Claude-written diagnostics; 96% judged non-leaking).
- Data: 630 per-decision instances (from ~2,000 Claude-synthesised trajectories, 11 domains), kept only if two strong models both solve them.
- BFCL v4 MT, Qwen3-4B (overall/base/missF/missP/long): base 19.4/24.5/19.0/14.5/19.5; GRPO 36.4/46.5/34.5/27.5/37.0; DAPO 38.3; Dr.GRPO 34.8; **Fission 40.9/51.5/42.5/30.5/39.0**. 8B GRPO 42.8 -> Fission 46.8. Static generic feedback gets only part of the gain (8B 44.0).
- Failure mode they target: small models "fall into repetitive invalid re-invocations" after a tool error (repeated `cd`), exactly our loop.
- Takeaway for us: **plain GRPO on ~630 single-decision instances already nearly doubles a Qwen3-4B on BFCL MT**; error-conditioned groups add ~4 more. Our env gives real error messages for free (no simulator needed).

### 2.2 RC-GRPO (arXiv 2602.03025)
- Diagnoses "variance collapse": after SFT the policy is peaked, all G rollouts agree, advantages vanish ("paradox of perfection").
- Stage 1: SFT on 50/50 successful and failed trajectories with a reward token (`<|high_reward|>`/`<|low_reward|>`) before each assistant turn (lr 1e-5, 5 epochs). Stage 2: GRPO where each group member is conditioned on a random token (p=0.5), G=5, lr 1e-6, KL 0.1; inference conditions on high.
- Reward: binary = BFCL state match x all essential calls present.
- **Trained on BFCL v4 itself (ground-truth trajectories), 720/80 ID split**: the reported 85% is in-benchmark and not comparable to held-out work. Idea worth keeping (reward-conditioned SFT keeps diversity for RL); their numbers are not.

### 2.3 Critical-State RL (arXiv 2609.24985, Salesforce)
- Train only the turn whose action actually moves the outcome: rank candidate turns by action-dependent reward variance (8 actions x 4 continuations per prefix) and apply the loss only to that call's tokens.
- Gemma-4-26B-A4B on BFCL v4 MT: miss_func trained at the **recovery** turn (the call after the function appears) 0.14 -> 0.28 (4 seeds); trained at the decision turn 0.14 -> 0.095 (worse). miss_param trained at the decision turn 0.435 -> 0.473. Targeted SFT "over-biases toward firing the tool and breaks the required refusal".
- Caveat: its Gemma study samples scenarios from BFCL test items.
- Takeaway: which turn gets the gradient matters; for missing-function the restore turn is the one to train (our `tool_unavailable` data has exactly that turn, and our 25-step GRPO run gained most there).

### 2.4 Bespoke Labs blog (Apr 2025) — GRPO on BFCL multi-turn base
- Qwen2.5-7B-Instruct, 100 BFCL v3 multi-turn-base questions (first turn only; in-benchmark), binary reward = BFCL state + response check. 3 GPUs training + 1 vLLM, lr 1e-6 constant, KL 0.001, grad clip 0.2, reference model refreshed every 100 steps, DAPO overlong filtering, 1,600 steps. 55% -> 78% on their 100 held-out questions.
- Lessons: completion length blow-up into gibberish was the main failure; KL removal and KL 0.04 both collapsed, **KL 0.001 was the only stable setting**; a gibberish penalty made it worse; **correctness-only reward was more stable than adding format and call-count terms** (reward hacking).

### 2.5 Fireworks "Best practices for multi-turn RL" (Dec 2025, vendor blog)
- RL on top of SFT; base should solve ~20% zero-shot (too low: no signal; too high: no gain).
- Trajectory-level outcome reward must dominate; add a small per-step penalty (e.g. -0.05) "avoids infinite loops"; a per-invalid-call penalty (e.g. -0.2); progress shaping only if needed (hackable).
- Keep tasks in the "learnable band"; curriculum from short to long; most RL bugs are environment bugs; final checkpoint is often not the best, select on held-out success.

### 2.6 Others (search snippets, not read in full)
- RAGEN / StarPO-S (arXiv 2504.20073): "echo trap" in multi-turn RL (reward variance collapse, entropy drop, gradient spikes); fixes = keep only trajectory groups with high reward variance, critic baseline, decoupled (higher) clipping.
- ToolRL (arXiv 2504.13958): fine-grained reward decomposition (format + name + parameter names + values) is more stable than exact match; GRPO from the base beat SFT-then-GRPO in their setting ("SFT initialization leads to memorization").
- Thinking Machines "LoRA Without Regret": LoRA matches full FT for RL even at very low rank; **optimal LoRA lr is about 10x the full-FT lr** (TRL docs example: 1e-5 LoRA vs 1e-6 full). So our LoRA lr 2e-5 is in the expected range, not too high.
- Thinking Machines "On-Policy Distillation": student samples, teacher scores every token (reverse KL); reported ~10x cheaper than RL; a 2026 follow-up says it needs an SFT warm-up when teacher and student think differently. A multi-turn tool-use recipe exists in the Tinker cookbook.
- "SFT or RL for tool-calling agents? A controlled study" (NeurIPS 2026, Laskar et al., abstract only): Qwen3 0.6B-32B; GRPO wins 29 of 54 cross-dataset settings but by under 1 point on average; SFT->GRPO rarely best.
- MT-GRPO/GTPO (arXiv 2604.02869): dense per-turn rewards "can catastrophically fail" (advantage misalignment); use a discounted-return hybrid.
- Marin issue #12264 (read earlier): SFT-induced loops; RL cut exact repeats 61.8% -> 0.3%; SFT demonstrations of waiting after unchanged output brought loops under 1%.
- Superfiltering (ACL 2024): a small model's **IFD score** (loss of the response with the instruction / loss without it) selects SFT data as well as a large model's; plain perplexity is a weaker signal. LoopTool selects **high**-perplexity samples (under the student) for its next training round.
- Evidence on SFT before RL is mixed: some papers need a cold start to teach the format (search agents collapse without it), others find SFT narrows exploration (vulnerability detection, ToolRL). Our base model already calls tools correctly 58% of the time on BFCL base, so a format cold start is not needed.

### 2.7 "When the Loop Closes" (arXiv 2612.11854, NeurIPS 2026 workshop, one author) — Qwen3.5 2B/4B/9B, TRL, LoRA r32
- SFT on 1,671 teacher trajectories left Qwen3.5-2B looping (86-90 of 100 runs hit the turn cap, 71% of calls redundant reloads); doubling SFT epochs did not help.
- Single-turn RLVR (GRPO, GSPO, DAPO-style, LUSPO, GDPO, ...) on the 4B: all null; reward variance collapsed (0.85-1.0 of groups zero-std by ~60 steps).
- **Repair = multi-turn RL that executes the tool loop in the rollout** (outcome GRPO, <= 8 turns, 100 steps, 2,205 prompts, disjoint from SFT data): 2B 4.3% -> 58.7% (3 seeds); turn-level credit, LUSPO and Ω-Pure no better than plain outcome GRPO. 48 of the 52 points arrive by step 25; best checkpoint step 50 (64%), then 59%, 56% at 75 and 100.
- Reward stack includes a term penalising **redundant repeated calls** and one for unclosed calls / empty turns.
- Engineering rules: key format rewards on closing tags (templates pre-open think), set rollout completion caps at or above evaluation caps, use >= 3 seeds and paired tests, check raw trajectories.

### 2.8 Misc
- GiGPO (verl-agent, NeurIPS 2025): step-level advantages by grouping identical states across rollouts ("anchor states"), +9 to 12 points over GRPO on ALFWorld/WebShop with the same rollouts. Follow-ups report its estimates can be unstable with few samples.
- Loop penalties: a hobbyist Qwen2.5-3B GRPO uses -0.30 per repeated identical call; a search snippet reports a per-step loop penalty cut loop rate to 15% vs 47% with sparse reward (not read in full).
- RFT / expert iteration (WebSailor, SWE-smith, B-STaR, EEF): SFT on the model's own (or a teacher's) successful rollouts as a cold start before RL; RFT favours easy tasks; iterating helps.
- StaGPO (arXiv 2610.24294): Qwen3.5-2B/4B GRPO with LoRA r32, **lr 3e-5**, 8 tasks x 8 rollouts, 80-120 steps, cold-start SFT on 33 of the model's own dialogues; users that withhold information ("[inaudible]") during training; tau2-retail 4B GRPO 47.1 -> StaGPO 51.0.
- CacheRL (arXiv 2606.14179): Qwen3-4B, GRPO LoRA r128 lr 1e-6, 16x16 rollouts, KL 0.15, repetition penalty 1.1 at sampling; no BFCL.
- Entropy-collapse literature (DAPO clip-higher, GSPO, Clip-Cov/KL-Cov): relevant only if entropy collapses in long runs; watch the entropy metric.

## 3. What the evidence says, in short

1. **On-policy RL in the real multi-turn loop is the thing that works for small tool agents** (When the Loop Closes, Fission-GRPO, Fathoming, PROVE, FireFly, Bespoke): it fixes the loops SFT creates and gains most on miss_func. Our own 25-step run agrees.
2. **Gains come early** (most within 25 to 50 steps) and the last checkpoint is often not the best: evaluate checkpoints.
3. **Prompt selection by difficulty** (keep prompts the model sometimes but not always solves) is the most consistent multiplier (Fathoming: random-depth GRPO gave nothing, frontier GRPO +14.5; FireFly, DAPO, Fireworks "learnable band").
4. **Reward**: outcome-dominant; small penalties for extra steps / repeated identical calls / invalid calls; partial credit helps small models but more terms can be hacked (Bespoke). Pure exact-match rewards make all-zero groups common.
5. **Group size 8 to 16** in every paper; we used 4 because of memory.
6. **LoRA is fine for RL** with lr ~10x the full-FT value (1e-5 to 3e-5).
7. **SFT on teacher trajectories is the risky part** (loops, over-asking, tau2 regressions in PROVE); safer SFT forms: on-policy rejection sampling (the model's own successes), a short cold start only for a skill RL can't discover, and data filtering by the student's IFD/perplexity.
8. **Positive-only RL biases toward calling** (Fathoming): asks/refusals need either explicit no-call targets or reward for them; our verdict already rewards correct asks and refusals.

## 4. Experiments (ordered; each is evaluated on the same 170 BFCL entries plus the loop metrics; >= 2 seeds before a claim)

| id | what | why (source) | status |
|---|---|---|---|
| R0 | replicate the 25-step 4B GRPO with a second seed | one seed is not a result | todo |
| R1 | longer run (100 to 150 steps), checkpoints every 25, evaluate each | gains early, peak before the end (Loop Closes) | todo |
| R2 | prompt pool from all envs (second cluster bundle), only blueprints whose recorded episode replays to 1.0 under the current checker | env diversity scales gains (EnvScaler, Fathoming, DIVE) | todo |
| R3 | frontier filter: probe each blueprint 4x with the current policy, keep 0 < pass < 1 (refresh periodically) | Fathoming, FireFly, DAPO | todo |
| R4 | reward + small penalties: -0.05 per step beyond the reference count, -0.3 per repeated identical call | PROVE efficiency, Fireworks, Loop Closes | todo |
| R5 | G=8 with the trainer on the 3090 (24 GB) and the sampler on the 4060 | every paper uses 8-16 | needs both GPUs |
| R6 | slice-level GRPO: one decision per prompt from accepted trajectories, reward = executing the predicted call(s) on the env and comparing state/args to the reference next call; error turns as fission prompts | Fathoming, Fission-GRPO, LoopTool; very cheap rollouts | todo |
| S1 | RFT: base 4B plays blueprints, keep its own successful episodes, SFT on them (gentle), then GRPO | on-policy SFT avoids the off-policy loops; RFT cold start (WebSailor) | todo |
| S2 | IFD / perplexity of every teacher SFT row under the 4B; drop the extremes; SFT on the middle; compare with S1 and with no SFT | Superfiltering, LoopTool; user's perplexity idea | todo |
| S3 | SFT cold start only on asks/refusals (withheld, tool_unavailable turns), then GRPO | Fathoming: positive-only RL biases toward calling | todo |

## 5. Filters and transformations applied to the data (for the paper)

- Tool results: the env-session envelope `{"ok": ..., "result"/"error": ...}` is removed; the model sees the body (success) or `{"error": ...}` (failure). Applied when rows are rendered (old data) and at generation (new data). `v1_sft.tool_body`.
- Tool-call arguments stored as JSON strings are parsed to objects before rendering.
- Teacher reasoning is dropped (instruct mode; it also leaked the teacher's system prompt in 52% of episodes).
- The teacher's system prompt is dropped from training rows and RL rollouts.
- Rows longer than the token budget are dropped, never truncated (local: 8k to 16k).
- RL prompt pool: blueprints from accepted episodes generated by the current checker only (old-checker episodes replay to <1 in 22% of cases).
- A rollout turn ends after three identical calls with identical results (`stalled`).

## 6. Experiment log (newest last)

- 2026-12-18 12:09 — **RL pool**: `scripts/rl_pool.py` on the second cluster bundle: 2,600 of 3,074 blueprints replay to 1.0 under the current checker (474 dropped). 22 envs (Zammad 204 ... Firecrawl 8); kinds plain 765, tool_unavailable 767, large_results 735, withheld 333; 2 to 8 turns (mostly 3-5). File `runs/v1/rl_pool_c2.jsonl`.
- 2026-12-18 12:02 — **R1 started**: 4B LoRA r32, lr 2e-5, G=8, token budget 14,336, 100 steps, checkpoints every 25; trainer on the 3090, sampler on the 4060 (bf16, max 32 sequences); prompts = the 90 Qwen4-generated blueprints (as the 25-step run).
- 2026-12-18 13:07 — **R1 finished** (63 min). Training metrics by quarter: reward on trained groups 0.31 / 0.72 / 0.60 / 0.28; all groups 0.22 / 0.42 / 0.40 / 0.21; calls per rollout 4.2 -> 6.5; tool-call failures 0.13 -> 0.04 -> 0.18; entropy steady (0.20-0.32); sampler/trainer logp gap 0.01-0.02, IS ratio 1.00. Peak in the middle, then decline: with 90 prompts and no KL the policy drifts after ~50 steps. Checkpoints 25/50/75/100 being scored.
- 2026-12-18 13:24 — **R1 checkpoints 25 and 50 on BFCL** (same 170 entries, instruct, fp8): base 58/8/38/35 (mean 34.8). Step 25: 54/12/24/50 (35.0). **Step 50: 64/20/40/60 (46.0)**, loops 1% of turns. First model at or above the base in every category; one seed, ±7 points per 50-entry category.
- 2026-12-18 13:41 — **R1 full checkpoint curve** (mean of base/missF/missP/long): step 25 35.0, **step 50 46.0**, step 75 38.3 (56/22/40/35), step 100 35.5 (58/16/28/40); base 34.8. Tracks the training reward (peak in the second quarter). Reading: with 90 prompts and no KL, the policy over-fits after ~50 steps. Next: seed replicate at 50 steps; then the 22-env pool (R2).

- 2026-12-24 07:32 — **Local queue L0/L1 trained; base on the larger BFCL subset (v2)**: L0 (filtered single-reply GRPO, 1,478 strict-filtered prompts, 100 steps, no KL, 3 h 02 min) and L1 (same + KL 0.005, 3 h 15 min) finished. Base Qwen3.5-4B on the whole v2 subset (instruct, fp8, eval seed 300): multi-turn base 51/100, miss_func 9/100, miss_param 37/100, long_context 46/100 (multi-turn 35.8%); old 170-entry subset 31/3/18/10 of 50/50/50/20, mean 38.5; web search 7.5% (11/100 with snippets, 4/100 without, local DuckDuckGo-style backend, not SearXNG) **[INVALID, audit 2026-12-25: 3,794 of 3,863 searches in this run returned nothing — the engines behind the local SearXNG blocked us after a few dozen queries — so the web-search score, and the weighted 47.2 below that includes it, were measured on errors; rescored on the fixed SearXNG in the full base 4B/9B web-search run]**; memory 52.7%; single calls non-live 85.9%, live 76.1%; irrelevance 82.1%; weighted subset total 47.2 (estimate on a subset, not the official score). The other categories were scored on a CPU copy (also the test of the cluster job's all-category scoring path). From L0 on, local scoring is the 400 multi-turn entries only (scripts/local_train/subset_ids_mt.py): `bfcl_run.py --run-ids` generates every id in the ids file, so the whole subset cost ~27 h per model on the 4060.

- 2026-12-24 07:56 — **L0 step 50** on the 400 multi-turn entries (v2 subset): base 50, miss_func 15, miss_param 40, long_context 44 of 100 (149/400 = 37.3% vs base 143/400 = 35.8%); old 170-entry mean 33.0 (base 38.5). Mixed: miss_func +6 and miss_param +3, base -1 and long_context -2; one seed, within sampling noise.

- 2026-12-24 09:15 — **L0 / L1 at steps 50 and 100** (400 multi-turn entries of the v2 subset, eval seed 300, base 143/400 = 35.8%, old-170 mean 38.5):

  | model | base | miss_func | miss_param | long_context | total /400 | old-170 mean |
  |---|---|---|---|---|---|---|
  | base | 51 | 9 | 37 | 46 | 143 (35.8%) | 38.5 |
  | L0 s50 (no KL) | 50 | 15 | 40 | 44 | 149 (37.3%) | 33.0 |
  | L1 s50 (KL 0.005) | 46 | 28 | 37 | 47 | 158 (39.5%) | 39.0 |
  | L0 s100 | 51 | 25 | 46 | 50 | 172 (43.0%) | 43.5 |
  | L1 s100 | 59 | 29 | 38 | 49 | 175 (43.8%) | 44.0 |

  | L0 s75 | 49 | 21 | 42 | 44 | 156 (39.0%) | 36.8 |
  | L1 s75 | 40 | 12 | 32 | 43 | 127 (31.8%) | 28.3 |

  Both runs gain mostly on miss_func (9 -> 25-29) and keep improving from step 50 to 100 (filtered single-reply GRPO, 1,478 strict-filtered prompts); KL 0.005 is ahead at step 50 (+9) and level at 100 (+3, within noise). One training seed, one eval seed. Step 75 (scored 2026-12-24 09:38 / 09:50) breaks the trend: L0 156 sits between its 50 and 100, L1 falls to 127 (below base) before 175 at step 100, so single checkpoints of one seed swing by ~40 entries; pick checkpoints on validation, not on one BFCL draw.

- 2026-12-24 20:20 — **L2 and L3 at step 50** (L2 trained on 1,379 prompts, not L0's 1,478: slice_roles.py thinned the reply slices to raise the share of continue-after-a-result prompts; same 400 multi-turn entries, eval seed 300, one training seed; base 143/400, L0 149 at step 50 and 172 at step 100, L1 175 at step 100):

  | model | base | miss_func | miss_param | long_context | total /400 | old-170 mean |
  |---|---|---|---|---|---|---|
  | L2 s50 (L0 + resume weighting) | 58 | 39 | 43 | 48 | 188 (47.0%) | 41.8 |
  | L3 s50 (L0 + 214 recovery prompts, 12.6% of 1,692) | 60 | 36 | 50 | 52 | **198 (49.5%)** | 45.0 |
  | **L3 s100** | 64 | 44 | 52 | 57 | **217 (54.3%)** | 52.0 |

  Paired per question (exact McNemar): L3 vs base +81/-26 (p 9e-8), vs L0 s50 +64/-15 (p 2e-8), vs L0 s100 +55/-29 (p 0.006), vs L1 s100 +56/-33 (p 0.02); L2 vs base +73/-28 (p 9e-6), vs L0 s50 +61/-22 (p 2e-5), vs L0 s100 +50/-34 (p 0.1); L3 vs L2 +50/-40 (p 0.34). The tests cover the questions only, not the training seed: L1 moved by 48 questions between checkpoints. L3 s100 (2026-12-24 21:14): vs base +94/-20 (p 1e-12), vs L3 s50 +47/-28 (p 0.04), vs L0 s100 +68/-23 (p 3e-6), vs L1 s100 +68/-26 (p 2e-5). It is the best of the 10 trained checkpoints (plus the base) scored on these same 400 questions and one training seed, with no validation or held-out score yet.

- 2026-12-24 20:47 — **L2 at step 100**: base 50, miss_func 31, miss_param 44, long_context 48 = 173/400 (43.3%), old-170 mean 39.5; it was 188 at step 50. More steps lowered L2, unlike L0 and L1 (one training seed).
- 2026-12-25 00:39 — **L2 from step 100 to 150** (L2x, resumed with its optimizer; same 400 entries): step 125 = 54 / 41 / 44 / 52 (base / miss_func / miss_param / long_context) = 191/400 (47.8%), old-170 mean 47.5; step 150 = 53 / 35 / 42 / 50 = 180/400 (45.0%), old-170 mean 42.5. L2's four checkpoints: 188, 173, 191, 180, so it is flat from step 50 on, within the swing of single checkpoints.
- 2026-12-25 03:39 — **L3 from step 100 to 150** (L3x, resumed with its optimizer; same 400 entries): step 150 = 70 / 51 / 49 / 63 (base / miss_func / miss_param / long_context) = **233/400 (58.3%)**, old-170 mean 56.0; the highest checkpoint so far. Step 125 = 62 / 34 / 48 / 55 = 199/400 (49.8%), old-170 mean 49.5. L3's four checkpoints: 198, 217, 199, 233, so one checkpoint moves by about 20-35 questions and step 150 alone is not a settled gain. One training seed. L0r (L0 again from step 0 to 150) started at 03:45.
- 2026-12-25 08:47 — **L0 again from step 0 to 150** (L0r, same 400 entries): step 150 = 62 / 27 / 49 / 56 (base / miss_func / miss_param / long_context) = 194/400 (48.5%), old-170 mean 46.0. Step 100 (scored 09:15) = 57 / 31 / 42 / 46 = 176/400 (44.0%), old-170 mean 45.75. L1r (0 to 150) started at 09:15.
- 2026-12-25 14:16 — **L1 again from step 0 to 150** (L1r, KL, same 400 entries, same training seed 300 as L1, so L0r/L1r show rerun noise, not seed variance): step 150 = 59 / 34 / 49 / 58 (base / miss_func / miss_param / long_context) = 200/400 (50.0%), old-170 mean 49.25. Step 100 (14:24) = 59 / 35 / 48 / 51 = 193/400 (48.3%), old-170 mean 49.5. Queue 3 finished; M1 (queue 4) started: smoke passed 14:43, the base kept 61 of 349 played tasks (60 web search, 1 memory), training on 1,692 single-reply prompts + 61 played tasks.

- 2026-12-25 18:11 — **M1 step 50** (mixed GRPO: L3's single-reply recipe + 61 played memory/web-search tasks, 1,692 prompts, share 0.15; same 400 multi-turn entries, eval seed 300, one training seed): 60 / 26 / 33 / 54 (base / miss_func / miss_param / long_context) = 173/400 (43.3%), old-170 mean 43.0; below L3 at step 50 (198/400) on the same prompts plus the played tasks: miss_func -10, miss_param -17 (one seed each). Training log: web-search rewards 0.125-1, rollout_error_frac 0 throughout, only 1 memory task kept by the filter (the base solves the Redis memory tasks every time). Step 100 and the memory + web-search scores (now on the fixed SearXNG) follow.
- 2026-12-25 — **Audit corrections (these change how earlier entries read):**
  (1) Web search: every local web-search score before 2026-12-25 (base on 12-24 and L0_s50) was measured while SearXNG's engines blocked us (base: 3,794 of 3,863 searches empty; L0_s50: 1,612 of 1,625) and is invalid. SearXNG now uses the cluster's engine set (load test 791/791), and a run stops after 20 empty searches in a row (src/eval/bfcl/qwen_local.py, shared with the cluster eval).
  (2) SFT loss: every SFT run finished before 2026-12-25 (local LoRA SFT/DFT/PSFT and the running cluster jobs 6753/6754) averaged the loss per row, not per token: transformers 5.17 gives Qwen3.5 no token count (`accepts_loss_kwargs=False`). v1_train.py now counts tokens across the batch (`--loss-norm token`, the default); the old behaviour is kept as `--loss-norm row_old` for comparisons.
  (3) Held-out envs: the SFT sets of those runs held about 60 single-turn and abstention rows of the three held-out envs (sms77, Duffel, Smartcar), so their held-out play scores are slightly optimistic. scripts/sft_rows.py and sft_splits.py now leave them out.
  (4) Checkpoints are picked on the same BFCL subset that is reported; the paper must say so.
- 2026-12-24 21:00 — **M1, a mixed run, built (not started)**: `scripts/local_train/local_mixed.sh`, `v1_rl_train.V1MixedLoop`. L3's recipe and prompts (1,692) plus memory (Redis, 89 tasks) and web search (Tavily corpus, 260), played to the end and scored by their verdict; the slices keep the reference-match reward. GRPO's advantages are standardised within one prompt's group, so the two reward scales never meet (Agent-World mixes two reward types in GRPO; TRL documents one reward function per task).
  - Local limit 12,288 tokens: Letta memory is left out (median longest session ~51k tokens), about half of the web tasks fit; the base plays every task 8 times first and only those solved in some plays but not all are kept (at least 60, else the run stops).
  - Played tasks are 15% of the prompts (repeated; each is seen several times in 100 steps, a small pool). Their advantages are scaled by 160 / the group's mean completion length, because the loss is a mean over tokens and a played task writes 10 to 20 times a reply's tokens.
  - Scored at steps 50 and 100 on the 400 multi-turn entries, and on memory (150) and web search (200), with L3 step 50 on the same two as the control. Mem0 stays out (user).
  - Checked: 80 of 80 teacher episodes replay to reward 1.0 through `v1_rl.play`; unit tests; a dry run of the script with the GPU steps faked. Not checked: a real GPU step of the mixed loop (`SMOKE=1` does 3).
  - The same script takes the v2 data: `NAME=M2 SHARED=... SLICES=...`.
- 2026-12-25 22:44 — **Full web search, base Qwen3.5-4B** (all 200 BFCL v4 web-search entries, 4060, SearXNG with bing/yahoo, search cache shared; 0 failed searches): web_search_base 62/100, web_search_no_snippet 36/100. Replaces the invalid 12-24 base number.
- 2026-12-25 22:02 — **M1 step 50, memory + web search** (3090, same setup): web_search_base 65/100, web_search_no_snippet 37/100, memory_kv 21/50, memory_rec_sum 16/50, memory_vector 41/50. Multi-turn of M1_s50 was 173/400. L3_s50 on the same suite is running (needed for the v2-full vs v2-nomw decision).
- 2026-12-25 23:09 — **L3 step 50, memory + web search** (3090, same setup as M1_s50_mw): web_search_base 55/100, web_search_no_snippet 39/100, memory_kv 31/50, memory_rec_sum 31/50, memory_vector 10/50. Dataset rule (0.3 x multi-turn + 0.4 x mean(web, memory), step 50, single-call parts measured for neither): M1 = 0.3 x 43.25 + 0.4 x mean(51.0, 52.0) = 33.6; L3 = 0.3 x 49.5 + 0.4 x mean(47.0, 48.0) = 33.9. M1 does not beat L3, so by the rule the reported dataset is **v2-nomw** (user's decision pending; M2 stays blocked).
- 2026-12-26 00:20 — **M1 step 100, memory + web search** (3090): web_search_base 50/100, web_search_no_snippet 28/100, memory_kv 29/50, memory_rec_sum 24/50, memory_vector 23/50 (step 50 had 65 / 37 / 21 / 16 / 41: web search fell from step 50 to 100). 6 failed searches, all in one entry (web_search_no_snippet_45: queries with region ru-ru that SearXNG answered with nothing); listed in bfcl/M1_s100_mw/search_failures.json.
- 2026-12-26 01:20 — **L3x step 150, single-call categories** (the small subset of subset_ids_v2: 200 entries, 12-42 per category; moved to the 3090 when it was free): simple_python 11/12, multiple 11/13, parallel 13/13, parallel_multiple 10/12, live_simple 9/12, live_multiple 7/12, live_parallel 12/13, live_parallel_multiple 10/13, irrelevance 37/42, live_irrelevance 33/42, live_relevance 12/16; weighted over these three parts 0.820. A small subset: the full single-call scores come from the base runs of local_queue7.sh and the final models.
- 2026-12-26 02:19 — **Base Qwen3.5-4B, full BFCL v4 single-call categories** (every entry, 3,641 with sub-entries, 3090; bfcl/full/base4b): BFCL summary Non-Live AST 80.15% (simple_python 345/400, simple_java 62/100, simple_javascript 31/50, multiple 182/200, parallel 148/200, parallel_multiple 171/200), Live 77.72% (live_simple 201/258, live_multiple 819/1053, live_parallel 12/16, live_parallel_multiple 18/24), Relevance 75.00% (12/16), Irrelevance 84.56% (irrelevance 221/240, live_irrelevance 681/884). The full web search (62/36) was copied into the same root, so the official overall is computed once multi-turn (800) and memory are in (running on the 3090). Summary script for full runs: APIGen-MT/scripts/local_train/full_scores.py.
- 2026-12-26 02:50 — **L3x step 150 (the best checkpoint so far), memory + web search** (4060; bfcl/L3x_s150_mw/L3x_s150_mw): web_search_base 75/100, web_search_no_snippet 48/100, memory_kv 33/50, memory_rec_sum 42/50, memory_vector 21/50 (web search 61.5, memory 64.0, agentic 62.7). Against base 4B's full web search (62 / 36): +13 and +12. 0 failed searches. The 4060's copy of the single-call subset was not stopped in time and also ran (bfcl/L3x_s150_single/L3x_s150_single): weighted 0.833 there vs 0.820 on the 3090 run of the same 200 entries (live_irrelevance 35 vs 33/42, live_multiple 8 vs 7/12) — a direct read of sampling noise on that subset.
- 2026-12-26 03:09 — base 4B's full multi-turn + memory run on the 3090 was stopped after 50 min (the 4060 finished L3x's scoring hours before its progress bar said, and L3 goes first); it runs again in local_queue7.sh. **L3xx (L3 from step 150 to 200) started 03:09, resumed at step 150 with its optimizer.**

## 7. Training-side design for the paper (what reviewers will ask; 2026-12-18)

The paper's claim is about the **data**: verified, stateful, graph-informed multi-turn episodes (arms A/B/C), and that they transfer to BFCL v4 and tau2. The training method is a means, so it must be (a) fixed across arms, (b) standard enough not to be the story, (c) shown not to be the only reason for the gains. Everything below is measured on the **full** BFCL v4 (all categories, overall score) and tau2, never on the 170-entry subset used for local direction-finding.

What a reviewer will want, in order of necessity:

1. **Checkpoint and hyperparameter selection on our own validation data, never on BFCL or tau2.** The local runs above read checkpoints off the BFCL subset; that is test-set selection and must not be repeated. Validation = play reward on held-out blueprints (a fixed set from the training envs plus a set from held-out envs), the same `v1_rl.play` the RL reward uses. Report the selected step and the rule.
2. **The data comparison under one fixed method, for each arm** (A vs B vs C), base model, and a public-data baseline trained the same way (APIGen-MT-5k as SFT; it has no environments, so it cannot be an RL baseline, which is itself a point for us: our episodes come with executable verifiers).
3. **Method comparison on one arm (the best), to show the data works beyond one recipe:**
   - SFT only (rows from accepted episodes; the classic APIGen-MT / ToolACE use).
   - RL only (GRPO on the arm's blueprints as tasks; our generation produces verifiable tasks, which most prior datasets cannot offer).
   - SFT cold start then RL (the common recipe; EnvScaler, DIVE, RC-GRPO). Include a *light* cold start (few hundred steps, low lr), because heavy SFT narrows RL exploration (RC-GRPO, vulnerability-detection study).
   - Optional: rejection-sampled SFT (the model's own successes) as the SFT variant that does not import teacher habits.
   Prior work splits on SFT vs RL (PROVE: SFT hurts tau2; EnvScaler: SFT then RL best; Laskar et al.: near tie), so showing all three on our data is informative, not decorative.
4. **Seeds**: at least 2 (better 3) per core cell, with a paired test on full BFCL (per-entry), as the Loop Closes paper does. One seed per cell is the norm in the prior work we compete with, so 2-3 seeds is a visible strength.
5. **Held-out environments** (transfer): train on a subset of envs, report BFCL/tau2 plus play reward on the held-out envs. Answers "is it the envs that resemble the benchmark?" Pair with the exposure labels of section 6 of `ablation-plan.md`.
6. **Data scale curve**: same method, 25 / 50 / 100% of the arm's data (EnvScaler, Fathoming and AgentScaler all show env-count curves; reviewers expect one).
7. **Compute matching**: report GPU-hours and tokens seen per run; compare methods at matched compute where they differ (RL rollouts cost more than SFT).
8. **No collateral damage**: a few general benchmarks (instruction following, e.g. IFEval, and a knowledge/maths set) for base vs trained, since tool RL can erode general ability (LoopTool reports this check).
9. **Reward ablation (secondary, RL only)**: verdict reward (ours) vs binary all-turns-pass vs verdict plus call penalties. Small, cheap, and it tells readers which part of the signal matters.
10. **Data-quality filter (secondary)**: SFT with and without the student-perplexity/IFD filter (user's idea; LoopTool and Superfiltering motivate it), same row count.

What is *not* worth a full cell: algorithm zoo (GRPO vs DAPO vs GSPO; "algorithm choice is second-order", Fireworks; the Loop Closes paper found variants null), turn-level credit schemes, LoRA vs full (cite LoRA Without Regret; use one).

Run budget at full scope (each cell = one training run, ≥2 seeds for the core): 3 arms x RL (6 runs) + base + APIGen-MT-5k SFT + method comparison on the best arm (SFT, SFT->RL: 4 runs) + held-out-env run (2) + scale curve (2 extra points) + reward ablation (2) + filter ablation (2) ≈ 20 runs. Core-only (arms x RL x 2 seeds, plus SFT and SFT->RL on one arm): ~10.

Local work from here follows this: fix the validation protocol first, then use the local GPUs to settle recipe questions (pool breadth, lr, steps, penalties) by validation reward, and keep BFCL-subset numbers as a sanity check only.
- 2026-12-18 14:12 — **Validation protocol in place**: `scripts/rl_split.py` splits the 22-env pool into train 2,230 / validation 108 (5% of each training env) / held-out envs 262 (n122_sms77, a016_duffel, a003_smartcar). `scripts/play_eval.py` scores a served model on these with the RL verdict. Checkpoints are chosen on validation from now on. R1b (seed 1, 50 steps) finished; evaluation queue started (base, R1b 25/50, R1 25/50/75/100 on validation).
- 2026-12-18 14:38 — **R1 does not replicate.** R1b (seed 1, otherwise identical) at step 50: BFCL subset 50/6/28/35 (mean 29.8) vs R1 step 50 46.0 vs base 34.8. Base on validation: mean reward 0.451, 38/108 solved; held-out envs 0.612, 43/80.
- **Cause found: the optimizer steps were nearly empty.** Logged per step (R1/R1b): 0.28/0.30 groups, 4.4/5.6 samples, ~900-1,060 trained tokens, 1 micro-batch. Papers use 16-128 prompts x 8-16 rollouts per step. The trainer consumes whatever the slow sampler has finished (multi-turn episodes on the 4060), so each update is a fraction of one group: high-variance updates explain the seed spread and the late drift. Fix: (a) gradient accumulation so a step holds >= 4 groups (slow on this hardware), and (b) slice-level GRPO (R6), where a rollout is one reply, so steps can hold dozens of groups.
- 2026-12-18 15:18 — **R1 step 50 re-scored with eval seed 301: 62/16/44/45 (mean 41.8)**, vs 46.0 at seed 300 and base 34.8. R1's gain holds across eval seeds; R1b's absence of gain is training variance (near-empty steps), not eval noise. R1b held-out envs 0.578 vs base 0.612 (40 vs 43 of 80 solved).
- 2026-12-18 15:20 — **S-GRPO 1 (slice level)** launched: 8,328 slices from accepted cluster2 episodes of the train split (13,124 longer than 36k chars left out), G=8, grad-accum 8, lr 2e-5, budget 12,288, completion 1,024, 100 steps, seed 0. Reward `v1_rl.slice_reward` (1.0 exact calls or correct no-call; partial capped at 0.5).
- 2026-12-18 15:35 — S-GRPO 1 batches now match the papers' scale: 11-15 groups, 88-120 samples, ~11-12k trained tokens per step (vs 0.3 groups / 5 samples in R1). ~2.5 min/step, sampler-bound (4060 at 98%, trainer 3%). Starting reward 0.70-0.78: many slices are already solved -> difficulty filter written (`scripts/slice_frontier.py`: K=8 at T=1.0, keep 0<solved<K plus 10% of never-solved-but-partial, as Fathoming), to run when the GPUs free.
- Planned order: evaluate S-GRPO 1 at 25/50 on validation; frontier-filtered slice GRPO (S-GRPO 2); light SFT cold start (LoRA lr 1e-5, 1 epoch, short rows; EnvScaler's helpful SFT was lr 1e-6 full FT) then slice GRPO from it (SFT->RL ablation); PROVE-style call penalty for the episode version.

## 8. Easy slices, never-solved slices, and where SFT fits (2026-12-18)

Observation (S-GRPO 1, steps 1-50): 72% of GRPO groups had all 8 rollouts with the same reward (`frac_zero_std_groups`; an earlier note said 85%, which was `reward_zero_std_groups`, the mean reward of those groups: 0.86, so they were mostly solved 8/8). Neither all-solved nor all-failed groups give a GRPO gradient.

The episodes are not easy: on whole-episode play the base model solves 38/108 validation blueprints (35%). What is easy is most single steps once an episode is sliced: 3,595 of 8,328 slices (43%) are text replies (any no-call reply currently scores 1.0), and many call slices are the obvious next call given the context. Episodes fail on a few hard steps (a wrong argument, a missing lookup, a loop), and one mistake fails the episode. Fathoming reports the same pattern and filters for it.

The two halves need different fixes:

| slice group | effect on GRPO | what fixes it |
|---|---|---|
| always solved (8/8) | no signal; wasted sampling | **difficulty filter** (`scripts/slice_frontier.py`) drops them. SFT makes this worse: imitating every step turns more slices into 8/8. |
| never solved (0/8) | no signal; GRPO cannot learn a move it never samples | **light SFT cold start** teaches the move, so the slice becomes sometimes-solved. |
| sometimes solved (0 < k < 8) | the only useful GRPO signal | kept by the filter; GRPO trains here. |

Plan, in order:
1. Run the difficulty filter with the base model: pass rate per slice (K=8, T=1.0), giving the always / never / in-between split.
2. Light SFT cold start on the never-solved slices (or on whole episodes) at a low learning rate (LoRA 1e-5, 1 epoch, short rows). It must stay light: our earlier SFT at lr 1e-4 / 5e-5 hurt BFCL (over-asking, loops), and RC-GRPO and similar work warn that heavy SFT narrows RL exploration.
3. Run the filter again on the SFT model, then GRPO on the slices that are now in between.

Also: tighten the text-reply reward. Today any no-call reply scores 1.0, so a needless refusal or question earns the same as the right answer. The reward should check the reply's kind (answer, question for a missing value, statement that a tool is unavailable) against the reference.

Comparison this gives, all scored on our validation set (then full BFCL and tau2 for the chosen runs):
- GRPO with the filter (no SFT)
- light SFT only
- light SFT, then GRPO with the filter
plus base. This is the SFT vs RL vs SFT->RL ablation of section 7, done on the same data.
- 2026-12-18 18:15 — **S-GRPO 1 step 50 (slice GRPO, full steps): first clear gain on our own validation.** Validation 62/108 solved, mean reward 0.644 (base 38/108, 0.451; R1b 40/108, 0.463). Held-out envs 48/80, 0.658 (base 43/80, 0.612). BFCL subset 66/18/42/25 (mean 37.8; base 34.8); long_context 5/20 vs 7/20 (2 entries). Loops ~1%. Step 25: BFCL 56/12/34/35 (validation pending). Difficulty filter started on GPU0 (base model, 2,000 slices, K=8, T=1.0, bf16).
- 2026-12-18 18:42 — S-GRPO 1 step 25 on validation: 51/108 solved (0.565), held-out 44/80 (0.621). So validation rises 38 -> 51 -> 62 over steps 0/25/50; step 50 is the pick so far, and training had not plateaued.
- Difficulty filter running (base model, both GPUs, bf16, max len 16,384). First 153 slices: solved 8/8 45%, 0/8 18%, in between 37%. S-GRPO 2 keeps the reward unchanged (only the filter differs), so the comparison with S-GRPO 1 isolates the filter; the stricter text-reply reward is tested separately afterwards.
- 2026-12-18 19:34 — **Difficulty filter, base model, 2,000 training slices (K=8, T=1.0)**: solved 8/8: 978 (49%); 0/8: 370 (18.5%); in between: 652 (32.6%); histogram 0..8 = 370/107/68/64/58/63/99/193/978. Kept 666 (652 in-between + 14 never-solved with partial credit). **S-GRPO 2** launched on those 666 (same settings as S-GRPO 1, 50 steps; ~1 epoch at ~13 groups/step).
- 2026-12-18 19:50 — Correction: the uniform-group share in S-GRPO 1 was 72%, not 85% (I had read `reward_zero_std_groups`, the mean reward of uniform groups, as their share). With the difficulty filter (S-GRPO 2) the share is 13% over the first 5 steps: almost every sampled group now gives a gradient.
- 2026-12-18 21:10 — S-GRPO 2 trained 50 steps (reward on filtered slices 0.69 -> 0.89, entropy stable ~0.17-0.21, uniform groups ~13%). Evaluation of steps 25/50 running.
- Cold-start data built: the 370 slices the base never solved (0/8): 304 call references, 66 text; 364 rows within 10,240 tokens (6 too long). Plan: LoRA SFT lr 2e-5, 2 epochs (light; earlier SFT at 5e-5-1e-4 on whole episodes hurt), then re-run the filter on these slices to check the moves became sampleable (pass rate > 0), then GRPO from the SFT model.
- 2026-12-18 22:00 — **S-GRPO 2 (filtered slices) scored.** Step 50: validation 61/108 (0.644), held-out 47/80 (0.645), BFCL subset 38/20/38/30. Step 25: validation 55/108 (0.597), BFCL 64/4/38/25. vs S-GRPO 1 step 50: 62/108, 48/80, 66/18/42/25. **The filter made training more sample-efficient (13% vs 72% uniform groups) but did not raise validation or held-out**; BFCL base at step 50 fell to 19/50 (S1: 33/50), to be inspected. Reading: filtering removes the easy, routine slices, which may also be what keeps routine calls (BFCL base) intact; a mix (frontier + a share of solved slices) is worth a test.
- Cold-start SFT running on the 3090 (364 never-solved slices, LoRA r16, lr 2e-5, 2 epochs, grad-accum 8, ~41 s/step, 92 steps).
- 2026-12-18 22:10 — **Why S-GRPO 2 lost BFCL base (33 -> 19 of 50).** Failure types, s1_s50 vs s2_s50: state mismatch 9 vs 17, empty turn (no call, text only) 4 vs 10, response mismatch 4 vs 4. Example (base_130): the user asks to buy 150 NEPT at 25.50; S-GRPO 2 answers "Would you like me to proceed with placing this order? Please confirm" instead of calling. Confirmation-style references are rare in our slices (1% of text references; 3 of 171 in the frontier set), so it is not copied from the data. Cause: in the filtered set 171 of 666 slices (26%) have a text reference, where any text reply scores 1.0 and any call scores 0; the base sometimes calls there, so these are exactly the "call or reply?" slices the filter keeps, and GRPO learns "when unsure, reply in text". In S-GRPO 1 the same slices were mostly 8/8 and gave no gradient. **Fix before more filtered runs:** (1) the stricter text-reply reward (the reply must do what the reference does: answer from results / ask for a named missing value / say the tool is unavailable; a confirmation request where the reference answers or acts is wrong); (2) keep the call/text balance of the frontier set equal to the full set's, or add back a share of solved call slices.
- 2026-12-18 22:35 — **Stricter text-reply reward** in `v1_rl.text_reward` (tests pass): when the reference asks the user a question (not a confirmation), the reply must ask too (else 0.2); when it does not, a reply that stops to ask permission/confirmation scores 0; empty replies 0. Applies to runs from now on (S-GRPO 1/2 used the old rule). Queued after the cold-start SFT (`after_cold.sh`): merge; score SFT-only on GPU0 (BFCL subset + validation + held-out); re-rate the 370 never-solved slices with the SFT model on GPU1 (new reward; stricter than the base's rating, so any rise is conservative). Base BFCL subset at eval seed 301 running for a noise estimate.
- 2026-12-18 23:20 — **Cold-start SFT (single next-step rows) broke multi-turn behaviour.** On the 370 slices it trained on, it works as intended: 196 of 370 are now solved at least once in 8 (base: 0), histogram 174/53/42/33/23/16/11/11/7. But whole conversations collapse: validation 0/108 (70 stalled turns), held-out 0/80, BFCL subset 0/0/0/0; it repeats the same call (e.g. `ls {"a": true}` 21 times in a row). Cause: 304 of 364 rows end in a call and only that message is supervised, so the model learns "call next" without ever seeing what follows a tool result; the same loop appeared in the earlier call-heavy SFT (E1u). A cold start has to supervise the rest of the turn too (the moves after the result, down to the reply), so the model learns to stop.
- **Base noise:** base at eval seed 301 = 50/2/26/40 (mean 29.5) vs 58/8/38/35 (34.8) at seed 300. Subset means move ~5 points between eval seeds; compare on validation, and average eval seeds on BFCL. R1 step 50 (46.0, 41.8) vs base (34.8, 29.5): about +12 on both seeds.

## 9. Why our SFT breaks multi-turn behaviour (diagnosis, 2026-12-18)

Online search for Qwen3.5 SFT failures: the documented case (ms-swift #9234 / #9276, fixed by PR #9279) is a train/inference template mismatch (trailing-newline trim on user messages and `<think>` boundary newlines), giving malformed or interrupted tool calls; the maintainer's advice is to compare training input_ids with vLLM's. Loop reports for hosted Qwen3.5 tie repeated identical calls to dropped `reasoning_content` in thinking mode (not our case: instruct mode). Sources: https://github.com/modelscope/ms-swift/issues/9234, https://github.com/modelscope/ms-swift/issues/9276, https://github.com/modelscope/ms-swift/pull/9279, https://github.com/farion1231/cc-switch/issues/2712, https://docs.nvidia.com/nemo/automodel/latest/recipes-e2e-examples/agent-sft.

Checks on our pipeline (12 training slices whose last message is a tool result, 7 with a text reference):
- Training render vs vLLM `/tokenize` (OpenAI path, string arguments): **identical ids 12/12**. Not the ms-swift bug.
- Greedy replies: HF base == vLLM base (sensible: answers after results, calls where needed). HF base + cold-start adapter (unmerged) == HF merged == vLLM merged: **12/12 start a call**, typically repeating the call just answered. So merge and serving are not the cause; the trained weights are.
- Labels: decoded spans are exactly the assistant message plus `<|im_end|>`, right after `<think>\n\n</think>\n\n`; loss shift correct.
- Loss barely moved (0.49 -> ~0.46-0.55; grad-norm 1.4-2.3), yet behaviour flipped. Reading: the damage is a shift of the **first-token decision** (`<tool_call>` vs text) at points where the base is near 50/50, not memorisation. 82% of the cold-start rows' supervised messages start with a call, and none teaches stopping after a result, so a small logit shift turns "answer after the result" into "call again".

Consequence for all SFT here: rows must keep the decision balance of real behaviour at every decision point, above all "after a tool result: answer or call?". Supervising whole turns (the selected move plus the rest of the turn down to the reply) gives 55% calls in the cold-start set (830 messages). Testing that (cold2) with the same light settings, judged first on the same 12 prompts, then validation.
- **Measured:** probability that the first reply token is `<tool_call>`, on the 12 after-tool-result prompts, base -> cold-start SFT: 0.006->0.967, 0.005->0.922, 0.012->0.982, 0.404->0.976, 0.008->0.986, 0.288->0.873, 0.01->0.974, 0.832->0.983, 0.686->0.998, 0.002->0.976, 0.02->0.963, 0.001->0.967. The base was not near 50/50; it was confident (mostly < 0.02 where text is right). 92 steps at LoRA lr 2e-5 moved this logit by ~8 nats while the mean loss moved 0.49 -> ~0.46. Explanation: in the never-solved rows the first token is the base's mistake (it answers where the reference calls), so that one token carries a loss of ~5 nats among ~85 supervised tokens; it dominates the gradient, and the cheapest way to lower it is a context-free bias toward `<tool_call>`. Lowering it from 5 to ~0 changes the mean by only ~0.06, which is why the loss curve hid it.
- Lessons for every SFT run: (1) watch per-position loss at the decision token (call vs answer), not the mean; (2) the data must contain the decision in both directions where the base errs (should answer but calls, and the reverse), or the model learns a bias, not a condition; (3) selecting rows by "the base fails here" concentrates exactly this one-sided signal; it suits RL (advantages are relative within a group, so a global bias earns nothing), not SFT.
- 2026-12-19 08:45 — **cold2 (rest-of-turn supervised, 55% calls) still bends the decision**: P(`<tool_call>`) where a text answer is right went 0.006->0.336, 0.012->0.553, 0.008->0.213, 0.01->0.134, 0.02->0.372, 0.001->0.249; on call references it went down in places (0.686->0.354). Text and call cases now sit at similar probabilities (~0.3-0.5): the SFT flattened the decision instead of sharpening it. **Cold-start SFT dropped for now**; GRPO is the method. (Note: GPUs sat idle ~9 h overnight after cold2 finished; an hourly watchdog now runs, and training and scoring are chained in one script.)
- 2026-12-19 08:50 — **S-GRPO 3** launched: S-GRPO 1's setup (all 8,328 slices, G=8, grad-accum 8, lr 2e-5, 50 steps, seed 0) with the stricter text reward. Compare with S-GRPO 1 step 50 (62/108 validation).

### 9.1 Fixes from the literature for this failure (2026-12-19)

- **DFT** (Wu et al., "On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification", ICLR 2026, arXiv 2508.05629): the SFT gradient is a policy gradient with implicit reward 1/p on the expert token, so low-probability tokens get unbounded weight. Exactly our case (the decision token at p ~ 0.006 dominated). Fix: weight each token's NLL by its stop-gradient probability. Implemented: `v1_train.py --objective dft` (unit test vs hand-computed value). https://arxiv.org/abs/2508.05629
- **PSFT** (Zhu et al., "Proximal Supervised Fine-Tuning", ICLR 2026, arXiv 2508.17784): PPO-style clipped ratio against the previous policy, so updates stay in a trust region; avoids entropy collapse and keeps the model explorable for RL afterwards. Next to implement if DFT is not enough. https://arxiv.org/abs/2508.17784
- **Data side:** refusal/decline templates in tool-use SFT data collapse a small model's willingness to call on BFCL ("Small agents should know what their tools do", arXiv 2610.35981); safety SFT on Qwen3-4B dropped BFCL multi-turn 64 -> 17 ("The Cold-Start Safety Gap in LLM Agents", arXiv 2606.07867); SFT data without "tool result -> continuation" examples kills multi-turn (NVIDIA forum report on Qwen3-8B); a small set of agentic traces restores tool use after domain SFT (Goedel Prover, arXiv 2604.08388). BalanceSFT (arXiv 2505.20192) balances training signals for function calling and reports less forgetting. Entropy-Adaptive Fine-Tuning (arXiv 2601.02151) masks "confident conflict" tokens to limit forgetting.
- **Plan (SFT ablation, same data, judged on the decision probe and validation):** natural whole-episode rows from the train split (all assistant messages supervised, as APIGen-MT/ToolACE) with CE vs DFT, LoRA lr 1e-5, 1 epoch; then PSFT; best one -> SFT then GRPO. A decision probe on validation slices (P(call) when the reference answers vs when it calls) is the first check for every SFT run.
- 2026-12-19 09:40 — Natural SFT data (train split, whole episodes, every assistant message supervised): 9,587 rows, 21,452 supervised messages, 55.3% calls; after a tool result the reference answers 8,572 times and calls 3,293 (72% / 28%), so the decision is taught both ways. For the CE vs DFT comparison: a random 2,600-row sample, of which 994 fit in 10,240 tokens (the local memory limit; this biases toward shorter episodes, note for the paper). Chain `orchestrate1.sh`: after S-GRPO 3 trains, GPU1 scores it while GPU0 runs SFT CE then DFT (LoRA lr 1e-5, 1 epoch), the decision probe on validation slices (base too), then validation/BFCL scoring of both.
- 2026-12-19 12:15 — **S-GRPO 3 step 50** (stricter text reward): validation 57/108 (0.620), held-out 48/80 (0.660); S-GRPO 1 step 50 was 62/108 and 48/80. BFCL subset pending. The stricter reward does not raise play scores; its purpose is BFCL base (S-GRPO 2 dropped it to 19/50 by asking for confirmation).
- 2026-12-19 12:12 — **Natural SFT, CE** (994 rows, 1 epoch, lr 1e-5): decision probe on 200 validation slices whose last message is a tool result: text references P(call) 0.088, decided right 100% (130); call references P(call) 0.534, decided right 51% (70). Unlike the cold-start sets, natural rows do **not** push the model toward calling. Base probe and DFT follow.
- 2026-12-19 12:25 — **S-GRPO 3 step 50 on BFCL subset**: 50/22/42/35 (mean 37.3); S-GRPO 1 step 50 66/18/42/25 (37.8); S-GRPO 2 step 50 38/20/38/30; base 58/8/38/35 (34.8, seed 300) and 50/2/26/40 (29.5, seed 301). The stricter text reward recovers base from S-GRPO 2's 38 to 50 but does not beat S-GRPO 1; differences between S1 and S3 are inside the ±5-point eval noise. Step 25 scoring running.
- 2026-12-19 13:05 — **S-GRPO 3 step 25**: validation 49/108, BFCL 50/12/34/25. Step 50 is better on every measure, as in S-GRPO 1.
- 2026-12-19 13:31 — **Decision probe, 200 validation slices ending in a tool result** (P(first token `<tool_call>`); decided right = argmax side matches the reference):

  | model | text refs (130): mean P(call) / right | call refs (70): mean P(call) / right |
  |---|---|---|
  | base | 0.026 / 100% | 0.500 / 47.1% |
  | natural SFT, CE | 0.088 / 100% | 0.534 / 51.4% |
  | natural SFT, DFT | 0.027 / 97.7% | 0.543 / 55.7% |

  Natural whole-episode data fixes the cold-start collapse (cold SFT drove text-ref P(call) to 0.87-0.99). DFT moves the call side most (+8.6 points right) while leaving the text side at the base level; CE leaks some call bias into text refs (0.026 -> 0.088). The base's weak point is the call side (calls when it should in under half the cases): this is where training must help. Validation/BFCL scoring of both follow.
- 2026-12-19 14:20 — **Natural SFT scored** (994 rows, LoRA, 1 epoch, lr 1e-5; base: validation 38/108, held-out 43/80, BFCL 58/8/38/35):

  | model | validation | held-out | BFCL base/missF/missP/long (mean) |
  |---|---|---|---|
  | SFT, CE | 43/108 | 35/80 | 38/0/16/20 (18.5) |
  | SFT, DFT | 44/108 | 38/80 | 56/6/34/35 (32.8) |

  DFT keeps BFCL at the base level (within noise) where CE loses 16 points, and both gain a little on validation while losing on held-out envs. So with this data, plain CE SFT hurts BFCL and DFT is neutral; neither matches GRPO (S-GRPO 1: 62/108, 48/80, 37.8). The CE collapse on miss_func (8 -> 0) fits the "learned to act, not to say a tool is missing" story. Next: **SFT(DFT) -> GRPO** ("sd": S-GRPO 3 setup on the merged DFT model), the SFT->RL arm of the ablation.
- 2026-12-19 14:40 — **sd (SFT-DFT -> GRPO) running**: merged DFT model as base, S-GRPO 3 setup. First steps: reward 0.69-0.77 (S-GRPO 3 started at 0.72), but **policy entropy 0.065-0.090 vs 0.20-0.26 in S-GRPO 3**: the SFT stage cut exploration to about a third, the entropy loss PSFT (arXiv 2508.17784) warns about for SFT->RL. If sd does not beat GRPO-only, PSFT (trust-region SFT that keeps entropy) is the next SFT variant to put in front of GRPO. ~228 s/step, ~3 h.
- 2026-12-19 15:05 — **PSFT implemented** in `src/v1_train.py` (`--objective psft`): per token -min(r, clip(r, 0.72, 1.28)) with r = p/p_old (paper eq. 6, eps 0.28); p_old from a snapshot of the trainable (LoRA) weights refreshed every 4 optimizer steps (the paper's best interval, Table 6: "upd.4"); the snapshot's log-probs come from one extra no-grad forward per row with the weights swapped in. At r = 1 the gradient equals CE's (unit test). Queued after sd: PSFT on the natural data (same 994 rows, lr 1e-5, 1 epoch; the paper used lr 1e-6 for ~10 epochs at full fine-tuning, we keep our LoRA SFT settings so CE/DFT/PSFT differ only in the objective), then probe + scoring; in parallel S-GRPO 1 step 50 re-scored with eval seed 301 (noise on the best model).
- 2026-12-19 18:10 — **Priority set by the user: BFCL v4 is the target; validation play is secondary.** Recipe choices are now made on the BFCL subset averaged over eval seeds 300 and 301 (single-seed differences under ~5 points are noise), with validation/held-out as a check against regressions. Final numbers come from the full BFCL v4, not the 170-entry subset, so the subset only ranks recipes; this selection protocol is reported in the paper. Consequence: R1 (episode GRPO, 46.0/41.8) is the strongest BFCL result but its steps were nearly empty and it did not replicate; **E1** (episode GRPO on the 2,230-blueprint train split, grad-accum 4, 50 steps) is queued after orchestrate3 to test whether full steps keep R1's gain and make it reproducible.
- 2026-12-19 18:25 — **sd (SFT-DFT -> slice GRPO, S-GRPO 1 setup, 50 steps) on BFCL subset: step 50 68/18/44/45 (mean 43.8), step 25 64/22/30/35 (37.8)** (seed 300). Best replicable-setup BFCL so far: S-GRPO 1 step 50 37.8, DFT SFT alone 32.8, base 34.8; only R1 step 50 (46.0, not reproduced) is higher. long_context 9/20 vs S-GRPO 1's 5/20. But validation play is lower: 44/108 (0.516; S-GRPO 1 62/108), with 12 context-cap turn errors (outputs too long), so the SFT start changes behaviour on our own long episodes. Needs the eval-seed-301 BFCL score before a claim; held-out pending.
- 2026-12-19 19:25 — sd held-out envs: step 50 44/80 (0.621), step 25 40/80 (0.584); validation step 25 43/108 (0.506). Base 43/80, S-GRPO 1 step 50 48/80. Many context-cap turn errors (21 of 80 held-out at step 50): the SFT start makes replies/episodes run long on our envs, which BFCL (shorter turns) does not punish. Check reply lengths before the next SFT->RL run.
- 2026-12-19 19:25 — User order: pause both GPUs after the current scoring (PSFT training + probe + PSFT scoring, S-GRPO 1 eval-seed-301 re-score) for a user experiment. orchestrate6 (seed-301 re-scores, PSFT 3 epochs, E1) cancelled; restart it when the user frees the GPUs.
- 2026-12-19 19:58 — **S-GRPO 1 step 50 at eval seed 301: 62/16/46/35 (mean 39.8)**; seed 300 was 66/18/42/25 (37.8) -> two-seed mean 38.8 (base 32.2 over the two seeds). The duplicate validation play of this re-score was stopped to free the 4060 for the user.
- 2026-12-19 21:20 — **PSFT (natural SFT data, LoRA, 1 epoch, lr 1e-5, eps 0.28, old policy refreshed every 4 steps) scored**: BFCL subset 30/2/20/15 (mean 16.8; CE 18.5, DFT 32.8, base 34.8), validation 39/108 (0.474; 15 stalled turns), held-out 39/80 (0.558). Decision probe: text refs P(call) 0.083 / 100% right, call refs 0.532 / 51.4% — almost identical to CE (0.088, 0.534, 51.4%). Reading: with a 4-step refresh and small per-step updates the ratio stays near 1, where the PSFT gradient equals the CE gradient, so this run was effectively CE (the clip never binds). PSFT only differs from CE when the policy moves >28% on a token between refreshes; the paper's setting is full fine-tuning with lr 1e-6 over ~10 epochs, where the trust region matters over the whole run. Next for this arm: measure the clipped-token fraction, and test a longer refresh interval (e.g. once per epoch) so the clip binds; DFT stays the SFT objective that keeps BFCL at base level.

### 2026-12-20 20:15: third eval seed, 4060 only (BFCL subset: base / miss_func / miss_param / long, mean of 4)

| model | seed 300 | seed 301 | seed 302 | mean |
|---|---|---|---|---|
| R1 step 50 (episode GRPO, 90 conversations) | 46.0 | 41.8 | 64/20/42/30 = 39.0 | **42.3** |
| sd step 50 (DFT SFT, then S-GRPO, stricter reward) | 43.8 | 66/20/30/45 = 40.3 | 64/12/34/35 = 36.3 | 40.1 |
| S-GRPO 1 step 50 | 37.8 | 39.8 | 58/12/34/35 = 34.8 | 37.4 |
| S-GRPO 3 step 50 (stricter reward) | 37.3 | 52/18/38/30 = 34.5 | 58/12/38/30 = 34.5 | 35.4 |
| nat_dft (DFT SFT only) | 32.8 | 56/10/38/40 = 36.0 | 56/6/30/35 = 31.8 | 33.5 |
| base | 34.8 | 29.5 | 58/8/18/40 = 31.0 | 31.8 |

Every trained model is above base on average; the gains are in miss_func and miss_param. R1 stays first over three eval seeds, but its second
training seed (R1b) scored 29.8, so the R1 result is not yet reproducible across training seeds; sd (DFT then S-GRPO) is the most consistent second.
The sd warm-up gain over S-GRPO 3 is 4.7 points over three eval seeds (6.5 on one seed).
PSFT rerun started 20:35 on the 4060 (`--psft-refresh 0`: the starting model is the old policy for the whole run; clip_frac logged).
- 2026-12-21 00:40 — **PSFT rerun (`nat_psft2`, `--psft-refresh 0`, same 994 rows, 1 epoch, lr 1e-5, 4060)**: the clip now binds: clip_frac 0 at the start, mean 0.087, 0.10-0.13 at the end (the 4-step refresh run never clipped). Decision probe: text refs P(call) 0.042 / 99.2% right, call refs 0.519 / 47.1% (CE 0.088/100%, 0.534/51.4%; DFT 0.027/97.7%, 0.543/55.7%). BFCL subset seed 300: 56/6/32/40 = 33.5 (old PSFT 16.8, CE 18.5, DFT 32.8, base 34.8). So a working trust region removes most of CE's BFCL damage, like DFT, but adds nothing over base; validation/held-out and seed 301 pending.
- 2026-12-21 01:30 — **nat_psft2 complete**: BFCL seed 301 54/4/26/40 = 31.0 (two-seed mean 32.3; base 32.2); validation 38/108 (0.466; 11 stalled, 11 context-cap), held-out 43/80 (0.605). Identical to base on every measure: with the trust region binding, PSFT on 994 rows neither hurts nor helps. Of the SFT variants only DFT, used as the warm-up before S-GRPO (sd), has shown a gain.
- 2026-12-22 15:40 — **RL pool rebuilt from the cleaned 5,555-episode set** (`runs/v1/rl_pool_clean_full.jsonl`, split `runs/v1/rl_split_clean`: train 4,761 / val 240 / held-out 406, 39 training envs, old split 2,230 / 19 envs). Filter as before: a blueprint is kept only if its recorded episode, replayed call by call, earns the full reward. First pass kept 4,572; 983 failed because the blueprints' checkpoints were recorded with the envs of generation time and the env fixes of 12-21/22 changed the states those calls reach (Duffel offers, Letta agents, Stripe cards, ...). New `scripts/rl_pool.py --refresh`: for a failing blueprint, replay its expected calls on today's envs (`reference_run`), re-record the checkpoints, and keep it only if the recorded episode reaches every refreshed checkpoint: recovered 812 + 11 Mem0. Dropped for good: 74 whose expected calls now fail on the fixed envs, 65 + 9 whose episode still differs. All 32 Mem0 episodes first failed for a reason of ours: the vendored server's `alembic.ini` has `prepend_sys_path = .`, so a run from the generator repo imported its `main.py` instead of the server's; fixed in `envs/a013_mem0/worker.py` (Mem0 tests 22 passed). None of the new train rows is in the old val/held-out files, so every run is still scored on the same val/held-out sets. Runs queued (orchestrate9, after E1 and DE1): EC1 = E1 recipe on the cleaned train split, DEC1 = DE1 recipe on it; each scored at steps 25/50, step 50 at eval seeds 300 and 301.
- 2026-12-22 14:47 — E1 started (episode GRPO, 2,230 train blueprints, grad-accum 4, 50 steps, base 4B; 3090 trainer, 4060 sampler). Steps are full this time (reward_trained 0.25-0.65 per step, R1's were mostly empty); about 60-100 s per step.
- 2026-12-22 16:10 — **The 148 left out of the pool, case by case** (`work/train/rebuild148.py`): every one is a stale blueprint, not a bad episode. 74 had expected calls that now fail on the fixed envs (all repaired episodes, mostly Stripe vault/Treasury/Issuing); 74 had episodes that reach the goal by another route than the blueprint. Rebuilt each blueprint's expected calls from its audited episode (successful calls; on a turn where every call failed because the product refuses the request, those calls with `expect_error`), re-recorded the checkpoints, kept only full-reward replays: 118 pass. Read every expected-error turn by hand: the replies quote the real error, say nothing changed and ask for a corrected value. Removed on reading: 2 Stripe episodes that call an endpoint the assistant has just said cannot work, and **all 25 Nextcloud out-of-office write episodes** (14 were already in the pool): the env is right (the real endpoint only sets the signed-in account's absence), but after finding this out the assistant keeps writing and clearing absences on admin when the user asked for another user. Final pool `runs/v1/rl_pool_clean_final.jsonl` 5,498 of 5,555 (57 out: 25 Nextcloud OOO, 2 Stripe, 30 that still cannot reach full reward: Mem0 random ids, restored tool never used, stalled replays); split `runs/v1/rl_split_clean` train 4,843 / val 241 / held-out 414. The 25 Nextcloud episodes are still in the SFT set: to handle before SFT.

- 2026-12-22 18:15, **E1 result** (episode GRPO from base, 2,230 train blueprints, 50 full steps; trained 1:24 h, steps never empty).
  BFCL subset, mean of base / long_context / miss_func / miss_param:
  | run | eval seed | base | long | miss_func | miss_param | mean |
  |---|---|---|---|---|---|---|
  | E1 s50 | default | 50 | 40 | 24 | 32 | 36.5 |
  | E1 s50 | 301 | 54 | 25 | 12 | 36 | 31.8 |
  | E1 s25 | default | 52 | 30 | 16 | 30 | 32.0 |
  Two-seed mean of E1 s50 = 34.1, vs base 31.8, sd 40.1, R1 42.3 (3-seed means).
  Validation conversations: s50 0.511 (46/108 solved), s50 seed 301 0.491, s25 0.482; base 0.451, sd 0.516.
  Held-out envs: s50 0.485 (31/80), s25 0.491; **base 0.612 (43/80), sd 0.621**. E1 is below base on held-out envs.
  Reading: full-batch episode GRPO on the old split raises miss_func (8 -> 12-24) and in-distribution validation, but loses on
  base/miss_param and clearly on held-out envs, i.e. it fits the training envs and does not transfer. R1's 42.3 came from
  90 conversations with near-empty steps, so the "more episode GRPO" path is not confirmed. Next in queue: DE1 (DFT warm-up
  then the same GRPO), then EC1/DEC1 on the cleaned split (39 envs), which tests whether more env diversity fixes the transfer.
- 2026-12-22 18:40 — **User order: sd and S-GRPO 1 on the cleaned set first; whole-conversation GRPO (E1 family) last; R1 (90 conversations) no longer counted.** DE1 on the old split was stopped at step 11 (not rerun). Queue `orchestrate10.sh`:
  1. DFT warm-up on cleaned natural rows (GPU0) while the 4060 rescores base, sd s50 and S-GRPO 1 s50 on validation/held-out with the longer context limit;
  2. **SC1**: S-GRPO 1 recipe (G=8, grad-accum 8, lr 2e-5, budget 12,288, completion 1,024, 50 steps; S-GRPO 1 itself was a 100-step schedule scored at step 50) on the cleaned slices;
  3. **SDC**: sd recipe (cleaned DFT warm-up, merged, then the SC1 GRPO);
  4. EC1, DEC1 (whole-conversation GRPO on `rl_split_clean`).
  Each run is scored at steps 25 and 50 (BFCL subset, validation, held-out) and step 50 again at eval seed 301.
- Cleaned training data: slices `runs/v1/rl_slices_clean_train.jsonl` = **16,949** (old 8,328; 29,378 left out as longer than 36k chars, same rule; 9,533 call / 7,416 text references). Natural SFT rows from the cleaned train split: 20,827 rows, 46,327 supervised messages, 55% calls (old 9,587). DFT warm-up data: a random 5,200-row sample (seed 0), of which **1,926** fit in 10,240 tokens (old 994 of 2,600; same length bias, note for the paper); 1 epoch, LoRA lr 1e-5, 241 optimizer steps.
- **Scoring context limit raised from 40,000 to 160,000 characters** (`play_eval.py --max-context-chars`, `CTX` in queue.sh; the vLLM window is 262k tokens). Reason: sd's held-out result (44/80) carried 21 context-cap turn errors, which measured our cap, not the model. BFCL was never capped. All runs from SC1 on, plus base/sd/S-GRPO 1 rescored, use 160,000; older numbers in this file used 40,000.
- 2026-12-22 22:47 — **SC1 crashed at step 27**: one cleaned slice was 23,360 tokens, past the local vLLM's 16,384 limit. The 36,000-character
  slice cap does not bound tokens (dense ids/hashes run at about 1.5 characters per token instead of 3.8). SDC, started on the same slices, was
  stopped at 22:55 with the rest of orchestrate10 (EC1, DEC1 not run); the local runs are superseded by the 48 h cluster job
  (`training-job-plan.md`), whose slices are capped by **tokens**. SC1 checkpoint 25 is scored on the 4060 for the record.
- 2026-12-22 23:35 — **S-GRPO 1's reward restored as an option.** The 2026-12-18 22:22 change (stricter text reward) had replaced the text branch of
  `v1_rl.slice_reward` in place. The original, recovered from the session log (written 14:39, the only definition before S-GRPO 1 launched at
  15:20), differs in one line: a reply without calls, where the reference has none, scored 1.0 whatever its text. It is back as
  `slice_reward(..., text="original")`, `v1_rl_train.py --text-reward original` and `slice_frontier.py --text-reward original`; the default stays
  strict. Copies of the files before this change are in the scratchpad (`*.before*.py`). Test: `test_original_text_reward_is_s_grpo_1s`.
- 2026-12-23 00:55 — **sd was scored on the wrong model.** `v1_train.py merge` always merged an adapter onto `Qwen/Qwen3.5-<size>`, ignoring the
  adapter's own base. sd's GRPO adapter was trained on the merged DFT warm-up (`sft_dft_base`, recorded as `base_model_name_or_path`), so every sd
  score above (BFCL 40.1 over three eval seeds, validation 44/108, held-out 44/80, and the 160k-context rescore) is of **base Qwen3.5-4B + sd's GRPO
  adapter, without the DFT warm-up**: a model nobody trained. The other runs started from the base and are unaffected; the DFT-only model was scored
  correctly. Fixed: merge now loads the adapter's own base (a hub id or a local checkpoint), checked on the 0.8B (an adapter trained on a merged
  model merges onto that model, not onto the base). The 48 h job uses the fixed merge, so its sd numbers are the first ones of the real sd.
- 2026-12-26 06:55 — L3xx (L3 continued from step 150 to 200, optimizer kept), 400 multi-turn entries (base / long_context / miss_func / miss_param, mean):
  s175 63/54/53/48 = 54.5%; s200 65/53/50/57 = 56.25%. L3 step 150 stays best (70/63/51/49 = 58.25%); base 51/46/9/37 = 35.75%.
  Going past 150 does not help on multi-turn (miss_param up at 200, base and long_context down). L3_s150 remains the GRPO pick. Next: queue7 (base 9B full BFCL v4 on the 3090, base 4B rest on the 4060), started 06:55.
- 2026-12-26 08:30 — **Base Qwen3.5-4B, full BFCL v4 (all 5,217 entries; official data_overall.csv): Overall 53.36%.**
  Non-Live AST 80.15%, Live 77.72%, Multi-turn 34.12% (base 100, long_context 89, miss_func 21, miss_param 63 of 200), Web search 49.00% (62 / 36 of 100),
  Memory 45.38% (kv 56, rec_sum 54, vector 101 of 155), Relevance 75.00%, Irrelevance 84.56%. Folder bfcl/full/base4b (web search from bfcl/web_full/base4b, same harness).
  Next on the 4060: L3 step 150 (L3x/ckpt/checkpoint-150) on the full BFCL v4 (l3x_full.sh, queue8.out), web search reused from bfcl/L3x_s150_mw.
- 2026-12-26 12:00 — Base Qwen3.5-9B full BFCL v4: web search finished (100 + 100 entries; search_fail_scan.py: 0 entries met a failed search, fails table empty). Scores come when the whole run ends (memory, multi-turn, single-call still running).
- 2026-12-26 11:50 — **L3 step 150 (L3x/ckpt/checkpoint-150), full BFCL v4 (all 5,217 entries; official data_overall.csv): Overall 63.40% vs base 4B 53.36% (+10.04).**
  | | base 4B | L3 s150 | gain |
  |---|---|---|---|
  | Non-Live AST | 80.15 | 86.02 | +5.87 |
  | Live | 77.72 | 79.13 | +1.41 |
  | Multi-turn | 34.12 | 56.50 | +22.38 (base 100→135, long_context 89→121, miss_func 21→92, miss_param 63→104 of 200) |
  | Web search | 49.00 | 61.50 | +12.50 (62→75, 36→48) |
  | Memory | 45.38 | 47.10 | +1.72 (kv 56→87, rec_sum 54→64, vector 101→68 of 155) |
  | Relevance | 75.00 | 75.00 | 0 |
  | Irrelevance | 84.56 | 82.19 | −2.37 |
  Memory vector drops 33 entries while kv and rec_sum rise; worth a look in the error analysis. Web search answers reused from bfcl/L3x_s150_mw (same checkpoint and harness). One training seed, one eval seed.

- **12-26 13:18, base Qwen3.5-9B, full BFCL v4 (local, 3090): official overall 55.36%** (base 4B 53.36%, L3 s150 63.40%). Non-live 85.90, live 79.72, multi-turn 31.13 (base 107, long 85, miss_func 1, miss_param 56 of 200), web search 55.00 (65/45 of 100), memory 52.47 (kv 65, rec_sum 65, vector 114 of 155), relevance 81.25, irrelevance 79.62. Web search: 0 failed searches; `fails` table empty. 9B's miss_func 1/200 checked by hand: on the turn where the missing tool is added, the model asks the user what to do instead of calling it (`empty_turn_model_response` on 162 of 200; base 4B had 114). That is how the model behaves, not a harness fault. Our 4B after GRPO (L3 s150) beats base 9B by 8.04 points overall.

- **12-26 14:50, why L3 s150 lost memory_vector (101 -> 68 of 155 vs base 4B).** In BFCL's vector backend the model first reads the prereq conversations and saves notes (small "core" memory, plus an "archival" store searched by similarity), then answers questions from those notes.
  - What it saved (5 final snapshots): base 4B 170 archival notes (72.7k chars) + 9 core; L3 s150 78 archival (29.5k chars) + 32 core; base 9B 213 archival + 14 core.
  - Prereq calls: base 4B archival_add 185, archival_update 112, core_add 56; L3 core_add 175, archival_add 78, archival_update 0, core_remove 48. L3 writes mostly to the small core memory, merges facts into a few long notes, and removes core notes when it fills up; details drop out (e.g. "35 years old" is in base's notes, missing from L3's).
  - 47 questions are wrong only for L3: in 29 the answer was never saved; in 17 it was saved but L3 did not find it, answering "I do not know" after retrieve_all; 1 had no final message. (14 are wrong only for base.)
  - L3's prompts contain no memory env tasks (6 of 1,692 mention core_memory), so this is a side effect of the multi-turn training: fewer, merged writes. kv gains for the same reason (one store, 56 -> 87); vector loses because archival is where its notes must go. Training on memory tasks did not fix it: M1_s100 (memory family in training) got vector 23/50 vs L3 s150 21/50 on the same 50-entry subset, and lost on kv, rec_sum and web search.

- **12-26 22:30, cluster status (pasted by the user; BFCL subset weighted, the cluster's subset incl. web and memory).**
  - Full-model SFT 4B (jobs 6786/6787, rows up to 131,072 tokens): u_ce_1e6 e1 38.2, e3 41.6 (multi-turn 36.5 -> 45.8, web 0.0, memory 20.0 -> 14.7, single calls 76.0 -> 83.8); r_ce_1e6 e1 39.1, e3 41.0 (web 0.0/1.0, memory 18/16). One epoch takes ~8 h (3 epochs 23-25 h). u_dft_1e6 at 1213/1545 steps, r_dft_1e6 at 336/1554. u_psft_1e6 and u_ce_5e6 failed in the earlier job 6753 (CUDA error in checkpointed attention); the other unsolvable runs have not started.
  - GRPO job 6785 (token budget 196,608): sd_filtered (DFT LoRA warm-up, then GRPO) s50 52.1, s100 51.9 (web 43.5/36.0, memory 53.3/52.7; held-out 227 then 213/414); sgrpo3_filtered (from base) s50 47.2, s100 43.7 (held-out 265 then 252/414); sgrpo1 at step 92/100. Steps took 760 s (sd_filtered), 265 s (sgrpo3) and ~370 s (sgrpo1), far slower than the local 12,288-token runs.
  - Reading: full SFT so far scores below GRPO and drops web search to ~0 and memory by a third; to check whether web 0.0 is the model or the eval.

- **12-26 22:17, L3r (L3 recipe, 0 -> 150 in one run, seed 300) full BFCL v4 at step 150: official overall 48.84%** — below base 4B (53.36) and far below L3 s150 (63.40, trained 0 -> 100 then resumed 100 -> 150).
  - By category (L3r vs L3 s150): multi-turn 35.87 vs 56.50 (base 89 vs 135, long 84 vs 121, miss_func 49 vs 92, miss_param 65 vs 104 of 200); memory 22.58 vs 47.10 (kv 12 vs 87 of 155); web 50.50 vs 61.50; live 66.91 vs 79.13 (live_multiple 689 vs 823); non-live 77.27 vs 86.02; relevance 50.0 vs 75.0; irrelevance 90.46 vs 82.19. No failed searches.
  - Training log: L3r's rollout reward rises to ~0.80 by step 21-31 like L3, then falls from step ~70 (0.69 at 71, 0.48 at 91, 0.51-0.63 from 101 to 141) while completions get longer (mean 100 -> 220 tokens, more hitting the 1,024 cap) and zero-std groups drop (0.91 -> 0.47-0.63). L3 instead keeps 0.79-0.86 to step 150. Same seed, but step-1 rollouts already differ (sampling is not deterministic), so L3r is in effect a second seed of the recipe, and it degrades after step ~70.
  - Reading: the L3 recipe is unstable across runs; L3's 63.40 is one run. Checkpoints s25-s150 of L3r are kept (scoring s50/s75 shows where it peaked).

**2026-12-27 02:19, 9B frontier filter done (local_queue10, both GPUs, strict text reward, 8 samples per prompt).** Main pool: 4,000 scored, 1,381 kept; solved histogram (0..8 of 8) [668, 187, 127, 129, 137, 165, 197, 401, 1989]: base 9B solves half the pool every time, against L3's 4B pool. Recovery pool: 741 scored, 224 kept, [538, 49, 33, 22, 15, 14, 23, 28, 19]. `L3_9b_prompts.jsonl` = 1,381 + 224 = 1,605 prompts. Bundle `v2-nomw-final-2026-12-27` uploaded at 02:19 (commit 50d69c9f; prompts L3_4b 40.8 MB, L3_9b 38.6 MB, different files), so the six final cluster jobs can start. Arm A training started 02:19.

**2026-12-27 06:40, arm runs moved to step 100 (user OK).** Arm A (532 prompts: 462 filtered + 70 recovery, L3 recipe) slowed from about 75 s per step to 21 min by step 117: 95% of prompt groups scored the same on all 8 samples (frac_zero_std_groups 0.88 to 0.95 from step 110), so the pool had no learning signal left and the trainer kept sampling to fill a batch. Stopped at step 117. The arms are compared at step 100 (arm A's saved checkpoint-100; arm C trained to 100). The LR is constant, so a 150-step run's step-100 checkpoint is the same as a 100-step run. At 100 steps the arms see each prompt about 1.5 times, close to L3's roughly one pass over about 1,250 prompts in 150 steps. The arm table's mixed-data row uses L3's step-100 checkpoint on the same half BFCL v4. APIGen-MT-5k keeps 150 steps (compared with L3 at 150). Queue: local_queue12.sh (queue12.out).

**2026-12-27 07:38, arm A step 100 on the half BFCL v4** (400 multi-turn of subset_ids_v2 + 50 + 50 web search, seed-0 sample): multi-turn base 58, long context 53, miss func 21, miss param 45 = 177/400 (base 4B on the same 400: 51/46/9/37 = 143; L3 step 100, all arms mixed: 64/57/44/52 = 217). Web search base 28/50, no snippet 19/50; 0 failed searches. Arm C training started 07:38.
- 2026-12-27 10:59, arm C step 100 (half BFCL v4, 4B, L3 recipe on arm C's 532 prompts): multi-turn base 58, long context 50, miss func 29, miss param 41 = 178/400 (arm A 177, L3 step 100 217, base 4B 143); web search base 26/50, no snippet 15/50 (arm A 28 and 19). search_fail_scan: 0 entries met a failed search.
- 2026-12-27 11:54, APIGen-MT-5k filter (base 4B, k=8, strict text reward, 4,000 prompts): 1,516 kept, histogram [369,127,107,107,152,193,278,547,2120] (2,120 solved 8/8, 369 never). GRPO 150 steps on the 1,516 started 11:54.
- 2026-12-27 16:53, **every run at 150 steps (user)**: the first apigen5k run (1,516 prompts) ran out of signal (92% zero-std groups, steps of 6+ min from step 80) and crashed at step 86 with CUDA out of memory on a long batch; its checkpoints 25/50/75 are kept. The arm table at step 100 and L3 step 100 are dropped. local_queue13.sh refills by the same filter rule: APIGen-MT-5k slices 4,001-12,000 of the same seed-0 shuffle (pool_more8000.jsonl; 42,000 slices were left), and 3,500 unscored train slices of each of arms A and C within the 12,288-token limit (arm_refill.py; 6,471 and 6,110 were left), then GRPO 150 steps (apigen5k_r, armA_r, armC_r) and the half BFCL v4. Arm pools: 532 + the same number of new kept prompts each, at most 1,692 (L3's pool). Need estimate from the stall points: ~2,700 kept for APIGen-MT-5k (~4,550 expected), ~760 per arm.

- 2026-12-27 18:41, APIGen-MT-5k refill filter (base 4B, 8 answers, strict reward) on 8,000 more of its slices (pool_more8000): 3,137 kept, histogram [708, 242, 242, 239, 281, 368, 598, 1152, 4170]. The new pool apigen5k_r = the old 1,516 kept + 3,137 = 4,653 prompts; GRPO 150 steps (L3 recipe) started 18:41.

- 2026-12-27, cluster final jobs so far (BFCL v4 overall without web search): 4B DFT alone 47.86 (base 4B 54.44), 4B DFT then GRPO (L3_4b, seed 300) 47.69; 9B GRPO alone: L3_4b 51.71 / 65.08 (seeds 300 / 301), L3_9b 59.36 / 55.54 (base 9B 55.45). Of DFT's 6.6-point loss against base 4B, 5.3 points are memory (45.4 to 24.1; memory_vector 101 to 36 of 155) and 1.7 multi-turn (34.1 to 29.6); single calls and irrelevance held or rose. Cause found: the warm-up's 5,000 rows came from v2-nomw's SFT rows, which hold no memory-family conversation (L3 had only 33 ordinary conversations calling Redis or Letta). Thinking (off in training, GRPO and scoring) and system prompts (absent from the GRPO prompts too) are not mismatches.
- Decision (user 2026-12-27): no more DFT seed jobs; rerun the two SFT+GRPO jobs (4B, 9B, seed 300) with the warm-up drawn from dataset v2's SFT rows (sft/dft_rows_v2.jsonl, bundle tag v2-nomw-dftv2-2026-12-27: 5,000 rows, seed 0, none from a GRPO prompt conversation; 3,819 multi-turn, 911 memory, 66 web search, 136 single-turn, 68 abstention). GRPO keeps v2-nomw's prompt sets. Precedent for different SFT and RL data: EnvScaler (140 envs for SFT, the other 51 for RL), EnvFactory (1,622 SFT and 953 RL conversations; SFT on user-interaction trajectories, RL on tool-call ones), DIVE (48k SFT + 3.2k RL), Agent-World (cold-start SFT, then 5K new RL samples), When the Loop Closes (GRPO prompts disjoint from the SFT corpus). The seeds job (10 seeds, 9B, L3_9b) now scores its two best seeds on the full BFCL v4.
