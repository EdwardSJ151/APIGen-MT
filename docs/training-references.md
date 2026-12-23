# Training references (SFT and RL for multi-turn tool use)

Sources read while choosing how to train on our data (2026-12-18 to 2026-12-20). Numbers are the sources' own. "Read in full" means a fetch of the paper
or page; "snippet" means only a search result or abstract was read, so check before citing. Experiment details and our own results are in
`rl-sft-research.md`; generation-pipeline papers (APIGen-MT, ToolACE, ToolACE-MT, PROVE, Grafting/Fathoming, EnvScaler, DIVE, FireFly, LoopTool,
AgentScaler, BFCL, tau-bench) have their own notes in `prior-work/`.

## 1. SFT on teacher trajectories is risky for small tool agents

| source | what it shows | read |
|---|---|---|
| "When the Loop Closes" (arXiv 2612.11854, NeurIPS 2026 workshop) | Qwen3.5 2B/4B/9B, TRL, LoRA r32. SFT on 1,671 teacher trajectories left the 2B looping (86-90 of 100 runs hit the turn cap, 71% of calls redundant); doubling epochs did not help. | full |
| PROVE (prior-work/prove.md) | SFT on the same data as RL: BFCL MT 26.2 vs RL 29.0, and SFT **regressed tau2 below base on 3 of 4 models**. | full |
| "The Cold-Start Safety Gap in LLM Agents" (arXiv 2606.07867) | Safety SFT on Qwen3-4B dropped BFCL multi-turn 64 -> 17. | snippet |
| "Small agents should know what their tools do" (arXiv 2610.35981) | Refusal/decline templates in tool-use SFT data collapse a small model's willingness to call tools on BFCL. | snippet |
| Critical-State RL (arXiv 2609.24985, Salesforce) | Targeted SFT "over-biases toward firing the tool and breaks the required refusal". Caveat: its Gemma study samples scenarios from BFCL test items. | full |
| RC-GRPO (arXiv 2602.03025) | After SFT the policy is peaked, all rollouts agree, GRPO advantages vanish ("variance collapse"). Trained on BFCL v4 itself (720/80 split): numbers not comparable. | full |
| ToolRL (arXiv 2504.13958) | GRPO from the base beat SFT-then-GRPO ("SFT initialization leads to memorization"). | snippet |
| Laskar et al., "SFT or RL for tool-calling agents? A controlled study" (NeurIPS 2026) | Qwen3 0.6B-32B; GRPO wins 29 of 54 cross-dataset settings, by under 1 point on average; SFT->GRPO rarely best. | abstract |
| Marin issue #12264 | SFT-induced loops; RL cut exact repeats 61.8% -> 0.3%; SFT examples of waiting after unchanged output brought loops under 1%. | full |
| Grafting/Fathoming (prior-work) | Frontier SFT 26.0 vs frontier GRPO 36.5 on BFCL v4 MT (Qwen3-4B). | full |
| NVIDIA developer forum report (Qwen3-8B) | SFT data without "tool result -> continuation" examples kills multi-turn behaviour. | snippet |
| FireFly (prior-work) | RL 41.5 vs SFT 35.9 (1 epoch) / 38.5 (3 epochs), base 28.1. | full |
| EnvScaler (prior-work) | Counter-example: SFT helped (4B BFCL MT 25.4 -> 34.9, +RL 38.0; RL alone 29.4), but at lr 1e-6, 3 epochs, thinking model. | full |
| DIVE (prior-work) | SFT then GRPO; RL adds about +6 points over SFT. | full |

Our own match: light LoRA SFT hurt BFCL; cold-start SFT on never-solved slices collapsed to 0 (loops), because one decision token dominated the
gradient (`rl-sft-research.md` section 9).

## 2. How fast RL learns (steps and checkpoints)

| source | what it shows | read |
|---|---|---|
| "When the Loop Closes" (arXiv 2612.11854) | Multi-turn outcome GRPO that executes the tool loop in the rollout (<= 8 turns, 100 steps, 2,205 prompts disjoint from SFT data): 2B 4.3% -> 58.7% (3 seeds). **48 of the 52 points by step 25; best checkpoint step 50 (64%), then 59% and 56% at 75 and 100.** Single-turn RLVR variants on the 4B all null (0.85-1.0 of groups zero-std by ~60 steps). Rules: rollout caps >= eval caps, >= 3 seeds, paired tests, read raw trajectories. | full |
| Fireworks, "Best practices for multi-turn RL" (Dec 2025, vendor blog) | Base should solve ~20% zero-shot; outcome reward dominant, small per-step penalty (-0.05) against loops, per-invalid-call penalty (-0.2); final checkpoint often not the best, select on held-out success. | full |
| LoopTool (prior-work) | Static training "quickly saturates", plateaus by iteration 2 and declines after 3. | full |
| Grafting/Fathoming (prior-work) | Gains in ~87 updates over 2 rounds; per-env marginal gains shrink as envs grow. | full |

Our own match: R1 peaked at step 50 and declined at 75 and 100.

## 3. SFT methods that limit the damage

| source | what it does | read | used |
|---|---|---|---|
| DFT, Wu et al., "On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification" (ICLR 2026, arXiv 2508.05629) | Weights each token's NLL by its stop-gradient probability (SFT = policy gradient with implicit reward 1/p). | full | `v1_train.py --objective dft` |
| PSFT, Zhu et al., "Proximal Supervised Fine-Tuning" (ICLR 2026, arXiv 2508.17784) | PPO-style clipped ratio p/p_old (eps 0.28): a trust region that keeps the model explorable for RL. | full | `--objective psft`, `--psft-refresh` |
| Superfiltering (ACL 2024) | A small model's IFD score selects SFT data as well as a large model's; plain perplexity is weaker. | snippet | not yet (perplexity filter idea) |
| BalanceSFT (arXiv 2505.20192) | Balances training signals for function calling; less forgetting. | snippet | no |
| Entropy-Adaptive Fine-Tuning (arXiv 2601.02151) | Masks "confident conflict" tokens to limit forgetting. | snippet | no |
| Goedel Prover (arXiv 2604.08388) | A small set of agentic traces restores tool use after domain SFT. | snippet | no |
| StaGPO (arXiv 2610.24294) | Qwen3.5-2B/4B GRPO, LoRA r32, lr 3e-5, 80-120 steps, cold-start SFT on only 33 of the model's own dialogues; users that withhold information; tau2-retail 4B 47.1 -> 51.0. | full | no |
| RFT / expert iteration (WebSailor, SWE-smith, B-STaR, EEF) | SFT on the model's own successful rollouts as a cold start; favours easy tasks; iterating helps. | snippet | planned (RFT) |

## 4. RL recipes for tool use

| source | what it shows | read |
|---|---|---|
| Fission-GRPO (arXiv 2601.15625, ACL 2026) | Qwen3-4B BFCL v4 MT 19.4 -> 36.4 with plain GRPO on 630 single decisions; failed rollouts turned into recovery prompts with error feedback: 40.9. lr 1e-6, G=8. | full |
| Grafting/Fathoming (prior-work) | GRPO on trajectory slices with frontier selection (keep 0 < pass < 7/8): 22.0 -> 39.7; random-depth GRPO no gain. Partial credit capped at 0.5 unless exact. Positive-only RL biases toward calling. | full |
| PROVE (prior-work) | Dense reward with an efficiency term (penalise calls beyond 1.5x reference); removing it costs 4.0-6.6. | full |
| Bespoke Labs blog (Apr 2025) | GRPO on BFCL MT base (in-benchmark): KL 0.001 the only stable setting; correctness-only reward more stable than adding format/count terms. | full |
| Thinking Machines, "LoRA Without Regret" | LoRA matches full FT for RL; optimal LoRA lr ~10x full-FT lr. | snippet |
| Thinking Machines, "On-Policy Distillation" | Student samples, teacher scores tokens (reverse KL); ~10x cheaper than RL; needs SFT warm-up when teacher and student think differently. | snippet |
| RAGEN / StarPO-S (arXiv 2504.20073) | "Echo trap" in multi-turn RL; keep high-variance groups, decoupled clipping. | snippet |
| MT-GRPO / GTPO (arXiv 2604.02869) | Dense per-turn rewards can fail (advantage misalignment); discounted-return hybrid. | snippet |
| GiGPO (verl-agent, NeurIPS 2025) | Step-level advantages via shared anchor states; +9-12 on ALFWorld/WebShop. | snippet |
| CacheRL (arXiv 2606.14179) | Qwen3-4B GRPO LoRA r128 lr 1e-6, KL 0.15; no BFCL. | snippet |
| DAPO, GSPO, Clip-Cov / KL-Cov | Entropy-collapse fixes (clip-higher etc.); relevant only if entropy collapses. | snippet |
| Loop penalties (hobbyist Qwen2.5-3B GRPO; search snippet) | -0.30 per repeated identical call; per-step loop penalty cut loop rate 47% -> 15%. | snippet |

## 5. Qwen3.5 SFT tooling issues checked

- ms-swift #9234, #9276, PR #9279: train/inference template mismatch (trailing newline, `<think>` boundary). We compared our training ids with vLLM's
  `/tokenize`: identical, so not our bug.
- cc-switch #2712: loops in hosted Qwen3.5 thinking mode from dropped `reasoning_content` (not our case: instruct mode).
- NVIDIA NeMo AutoModel agent-SFT recipe.

## 6. What this means for the paper

1. On-policy RL in the real multi-turn loop is the method that works for small tool agents; most of the gain comes within 25-50 steps, so
   checkpoints must be selected on held-out data.
2. Teacher-trajectory SFT is the risky step; it needs to be gentle (DFT/PSFT, low lr), balanced at the "call or answer after a tool result"
   decision, or on the model's own successes (RFT).
3. Reviewers will expect SFT vs RL vs SFT->RL on the same data (PROVE, EnvScaler, Laskar et al. disagree), >= 3 seeds, and a data-scale curve.
