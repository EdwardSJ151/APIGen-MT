# LoopTool (ACL 2026 long, paper 968)

## 1. Source
- Title: "LoopTool: Closing the Data–Training Loop for Robust LLM Tool Calls" (Zhang, Jiao, Du, Yu, Lu, Liu, Zhang; SJTU and Xiaohongshu).
- Venue: Proceedings of ACL 2026 (Vol. 1 Long Papers), pp. 21144-21164.
- Version read: the camera-ready PDF at https://aclanthology.org/2026.acl-long.968.pdf, 21 pages, 8.7 MB. I extracted the text with pdftotext and read all of it, including the appendices (A-L) and the table and figure captions.
- Unreadable parts: figure graphics (the plotted numbers in Figs. 2-5 came out garbled) and the Fig. 1 diagram. I took numbers from tables where possible.
- Code: "https://github.com/DeepExperience/LoopTool" (named in the abstract). I did not open it (unverified).

## 2. Goal and claims
- Problem: "tool learning is hampered by the static synthetic data pipelines, where data generation and model training are executed as two separate, non-interactive processes" (Abstract).
- Contribution: a "fully automated, model-aware data evolution framework" with three modules, GCP, JGLV and EDDE, tied to GRPO training (Abstract, Sec 1).
- Claim: "LoopTool-8B significantly surpasses its 32B data generator and achieves new state-of-the-art results on the BFCL-v3 and ACEBench benchmarks for its scale" (Abstract).
- Cost claim: one open-source model, Qwen3-32B, is both generator and judge, so no closed-source API is used (Sec 1, Conclusion).
- The "SOTA" claim is for 8B open models. In Table 1, BFCL-v3 overall 74.93 ranks 3rd behind xLAM-2-70b (78.45) and xLAM-2-32b (76.43).

## 3. Pipeline, step by step
Seed stage (Sec 3):
1. Hierarchical Dual-Tree API synthesis (Sec 3.1). Real APIs from public sources (Liu et al. 2025, 2024, i.e. ToolACE and APIGen) are mixed with synthetic APIs.
   - Each application domain gets a Context Tree and a Constraint Tree.
   - Context Tree: "topical scope and functional granularity, from coarse categories at the root to fine-grained specializations at the leaves".
   - Constraint Tree: "naming conventions, parameter types and counts, and output formats".
   - One leaf path is sampled from each tree and merged into an LLM prompt to synthesize an API. Examples are in App. I, Figs. 6-7.
2. Multi-agent dialog simulation (Sec 3.2) with four roles.
   - Planner: designs the dialog flow from a sampled tool subset and a target number of turns.
   - User: follows the outline, "supplying missing information such as parameters".
   - Assistant: selects APIs, infers parameters, calls tools or answers.
   - Tool agent: "generates simulated outputs" (an LLM simulates tool outputs).
   - The dialog runs "until the predefined length is reached".
3. Two-stage verification.
   - Rule-based: "API syntax, parameter completeness, type consistency, and adherence to schema definitions".
   - LLM-based (Qwen3-32B): "contextual appropriateness and alignment with user intent" per tool call.
   - "Only dialogs passing both stages are retained."
4. The generator model for the seed stage is not stated except for the verifier, which is Qwen3-32B (not found for the simulator roles; the Conclusion says "trained solely on data generated and judged by Qwen3-32B").
5. Counts: Dseed is 28k tool call samples (Sec 5.3.2). Pass and reject counts at each filter are not found.

Iteration loop (Sec 4, Algorithm 1 in App. D), per iteration j:
1. GRPO-train policy on Dj, which gives πθj.
2. GCP: greedy-decode every training instance. A match with the label means "mastered". A mismatch goes to JGLV. Per-sample perplexity is computed (Eq. 3), and matched samples with high PPL are kept as D_HPPL. The PPL threshold or top-k is not found.
3. JGLV: Qwen3-32B compares the reference label and the model prediction and outputs one of PRED_WRONG, LABEL_WRONG, BOTH_CORRECT, BOTH_WRONG, plus a short error analysis.
   - PRED_WRONG: kept for retraining (D_PW).
   - LABEL_WRONG: the label is replaced by the model prediction (D_LR).
   - BOTH_CORRECT: only high-PPL ones are kept (D_HPPL).
   - BOTH_WRONG: "directly discarded to avoid propagating noisy supervision".
   - Algorithm 1 lines 15-16 say "BOTH_CORRECT, BOTH_WRONG: Discard sample", which conflicts with the Sec 4.3 text that keeps high-PPL BOTH_CORRECT. The latter is the more detailed statement.
4. EDDE: error seeds D_ES = D_PW ∪ D_LR. For each seed, the generator LLM gets the tool subset, context, correct call, wrong call and error analysis, and writes k=4 new samples (Sec 5.1). The prompt keeps the structural difficulty ("argument complexity, multi-step dependencies") and adds "scenario diversification constraints" (a scenario focus and a parameter strategy; the set of scenarios is not listed, not found). New samples go through the same two-tier validation as the seed data.
5. Next dataset (Eq. 5): D_{j+1} = D_ES ∪ D_EE ∪ D_HPPL ∪ D_Seed-new. D_Seed-new is "a small untrained subset" of the original seed.
- Counts (Table 3, total fixed at 18,304 per iteration; D1 is 100% seed): D2 = 1919 ES / 6566 EE / 4187 HPPL / 5632 seed-new; D3 = 3386 / 8066 / 4036 / 2816; D4 = 3731 / 8169 / 4996 / 1408. The seed share falls 100, 30.77, 15.38, 7.69%. How the 18,304 total is capped (which samples are dropped when the pools exceed it) is not found.
- JGLV label counts (Table 11, Qwen3-32B): Iter 1: 14899 both correct, 1486 both wrong, 1152 pred wrong, 767 label wrong. Iter 2: 13917 / 1001 / 2257 / 1129. Iter 3: 13649 / 924 / 2734 / 997. These sum to about 18.3k, so JGLV was applied to the whole set in each round, with the high-PPL filter applied after.

## 4. Tools and environments
- Tool sources: public real APIs plus tree-synthesised APIs (Sec 3.1). The number of tools, domains or clusters is not found.
- Environments: none are built. Tool outputs are simulated by an LLM "Tool Agent" (Sec 3.2). No state is initialised and there is no executable backend.
- Training samples are single-step: a tool subset T, the dialog context c_t and a target call a*_t (Sec 4.1). Rollouts do not execute anything. The reward is an AST match against the reference.
- Tool subsets are "sampled" for the Planner (Sec 3.2); the sampling rule is not found.

## 5. Dependencies and ordering
- No explicit tool-dependency graph, producer/consumer relation or precondition model is used anywhere. Checked all sections and appendices.
- Related mentions:
  - The EDDE seed preserves "structural difficulty (e.g., argument complexity, multi-step dependencies)" (Sec 4.4). This is carried only implicitly through the error seed and the prompt.
  - The Fig. 8 instruction tells the model: "If ... the parameters of subsequent function calls depend on the results of previous calls, then decompose it into multi-step calls. You only need to return the result of the first step."
  - Table 5 text: later failures are "hard planning, dependency, and state-tracking failures" (Sec 5.3.3, Table 10 discussion in App. B.4). This is an interpretation. The failure categories (syntactic and schema, parameter, reasoning and context) are not defined in the paper, and how failures were classified is not found (who or what labelled them is not stated).
  - The Constraint Tree (Fig. 7) is about API signatures, not dependencies.
  - ToolMatch is a strict AST match of function name and argument values; it has no ordering notion beyond what the label contains.

## 6. Task and conversation generation
- Multi-turn is generated by the 4-agent simulation to a predefined turn count (Sec 3.2). The user agent provides missing parameters in later turns.
- Abstention and clarification: the instruction prompt (Fig. 8) tells the model to "point it out" when no function fits or a required parameter is missing, and to "ask for clarification". The paper does not describe how such samples are generated or how many exist. The BFCL irrelevance gain on Llama (48.46 to 83.93 in Table 12) suggests they are present (inference, unverified).
- Training example format (Sec 4.1, App. J, Figs. 9-10):
  - Each multi-turn dialog becomes several samples (T, c_t, a*_t), one per assistant tool-call turn, with the history as context.
  - Output: a `<think>...</think>` trace plus `<tool_call>{"name":..., "arguments":...}</tool_call>`, with parallel calls as several tool_call blocks.
  - Fig. 10: the history includes prior assistant tool calls, `<tool_response>` turns and the assistant summary, and the label is the call for the last user query.
- Table 5 / Table 10: multi-turn ratio rises 50.0, 62.7, 66.5, 70.9% and average turns per sample 2.1, 3.4, 4.8, 5.2 over the four iterations. Avg PPL 1.123, 1.287, 1.551, 1.638.
- Example EDDE input and output are in Fig. 16 (a login then a get-tickets call; the new sample changes names and adds a status filter).

## 7. Validation, filtering, deduplication, decontamination
- Seed and EDDE data: the rule-based plus Qwen3-32B check (Sec 3.2, 4.4).
- Label noise: JGLV (Sec 4.3), with a Qwen3-32B vs GPT-4o agreement study (App. E, Table 11). Agreement is "> 97%" per iteration (97.3, 98.8, 97.6). Counts of each class for GPT-4o are close to those of Qwen3-32B.
- Selection is the only dedup-like step ("scenario diversification constraints" within one error seed). Dedup across samples: not found.
- Decontamination or overlap analysis against BFCL or ACEBench: not found.
- The judge sees reference and prediction as "Response 1/2" and returns a verdict plus error analysis (Fig. 11). Whether the order is randomised: not found.
- The JGLV decision is made without executing anything; it is a comparative judgement, with the prompt asking about correctness, parameter accuracy, function selection and completeness.

## 8. Training recipe
- Base: Qwen3-8B (main); Llama-3.1-8B-Instruct (App. F); Qwen3-0.6B/1.7B/4B (Fig. 4).
- Pure RL (GRPO, Verl), no SFT warmup ("pure RL fine-tuning", Sec 5.1). Binary reward: 1 if ToolMatch (function name and parsed arguments match), else 0 (Eq. 1).
- Table 7 hyperparameters: train batch 128, max prompt length 4096, max response length 1024, lr 1e-6, PPO mini batch 128, KL loss off, entropy loss off, clip ratio low 0.2 and high 0.28, number of rollouts 12 (Sec 5.1 says rollout temperature 1.0), rollout mini batch 2, GPU memory utilization 0.5. Two epochs per iteration, init from the previous checkpoint, optimizer reset each iteration. Loss masking: not found.
- Four iterations. Extra rounds past 4 decline (Table 9): overall 74.93, 74.62, 74.24 for iterations 4, 5, 6.
- Cost (Table 13, GPU hours on 8 H800): GCP 1.05-1.14, JGLV 2.83-3.49, EDDE 6.49-8.07, GRPO 171.96-188.45 per iteration. "per-iteration data evolution cost is only 6% of the GRPO training cost".
- Multi-turn rendering: each assistant tool-call turn is its own single-step sample (Sec 4.1). The model never trains on whole-dialogue rollouts and there are no environment rollouts.
- Thinking: the model emits `<think>` before the call. Qwen3-8B is run (as FC) on the benchmarks. How think-mode is handled at evaluation is not found.

## 9. Evaluation
- Benchmarks: BFCL-v3 (leaderboard as of 2025-06-14; 4,951 cases, 3,951 single-turn and 1,000 multi-turn, App. B.1) and ACEBench English (as of 2025-07-21). Generalization: MMLU-redux, IFEval, LiveCodeBench, Math-500, AIME24, AIME25 (Table 6).
- BFCL v4 and tau2-bench: not evaluated (tau-bench and tau2 appear only in related work).
- Protocol: "official evaluation scripts". Decoding, seeds, number of runs and statistics: not found, and no confidence intervals are given, so single runs appear to be used (unverified). Qwen3-8B (FC, self-host) is the authors' own row (65.19); the other rows are public leaderboard numbers.
- BFCL-v3 held-out: the benchmark data was not used for training, as far as stated; no explicit statement (not found).
- ACEBench Agent uses gpt-4o as the user simulator (App. B.1).

## 10. Ablations
Table 4 (BFCL-v3 overall / non-live / live / multi-turn):
- Iter 1: 71.20 / 87.10 / 81.34 / 44.62.
- Iter 2 full: 73.00 / 88.42 / 82.10 / 49.00. Variants: w/o High-PPL 72.31 / 88.17 / 81.59 / 46.25; w/o JGLV 71.30 / 87.90 / 82.05 / 43.88; Remove EDDE 71.50 / 88.06 / 81.47 / 45.00; HighPPL-Replace 72.50 / 88.10 / 82.36 / 47.88; Error-Seed Repetition 72.38 / 88.40 / 81.87 / 46.88.
- Iter 3 full: 74.34 / 89.79 / 84.01 / 49.75. Variants: w/o High-PPL 73.50 / 89.12 / 82.79 / 48.90; w/o JGLV 72.61 / 89.17 / 82.59 / 46.25; Remove EDDE 73.12 / 88.75 / 82.45 / 48.75; HighPPL-Replace 73.28 / 89.40 / 83.96 / 46.88; Error-Seed Repetition 73.43 / 88.15 / 83.74 / 48.38.
- Most damaging at iteration 2: w/o JGLV (-1.70 overall) and Remove EDDE (-1.50). At iteration 3: w/o JGLV (-1.73).
- Closed-loop controls (Table 8, overall, iterations 2/3/4): LoopTool 73.00 / 74.34 / 74.93; open-loop random expansion 72.04 / 72.80 / 72.95; random error seeds 72.35 / 73.10 / 73.45; static curriculum 72.40 / 72.55 / 72.68; static training on Dseed 72.18 / 73.45 / 73.26. Text: "+1.98" over open-loop at iteration 4 and "+1.48" over random error seeds.
- Error-seed accuracy (Fig. 3, graphic garbled): the full loop does best on the original hard seeds; repeating seeds does not fix them (Sec 5.4).
- Model size (Fig. 4): 0.6B gains +0.70 and 8B gains +1.80 from iteration 1 to 2 (Sec 5.5).
- Llama-3.1-8B (Table 12): overall 49.72 (original), 53.99, 56.39, 61.00; multi-turn 9.62, 11.75, 14.12, 18.13; irrelevance 48.46, 75.29, 82.55, 83.93.

## 11. Results
- BFCL-v3 (Table 1): LoopTool-8B overall 74.93, non-live AST 89.52, live 84.72, multi-turn 50.88, relevance 61.11, irrelevance 87.67. Qwen3-8B (FC) 66.34 / 88.81 / 78.54 / 33.00 / 77.78 / 79.08. Qwen3-32B (FC) 69.25 / 88.90 / 77.83 / 43.12 / 72.22 / 75.79. GPT-4o-2024-11-20 FC 71.71 / 86.81 / 78.85 / 50.00 / 83.33 / 81.31. xLAM-2-8b-fc-r 72.04 / 84.40 / 66.90 / 69.12 / 77.78 / 64.34; xLAM-2-70b multi-turn 75.00, xLAM-2-32b 67.12.
  - So LoopTool-8B's multi-turn (50.88) is below xLAM-2-8b (69.12) and xLAM-2-32b, and its relevance (61.11) is lower than Qwen3-8B's (77.78). Its gains concentrate on live, non-live and irrelevance.
- BFCL multi-turn went 31.25 (Qwen3-8B self-host) to 44.62 (iter 1), 49.00, 49.75, 50.88 (Fig. 2, Table 4, Table 9).
- ACEBench (Table 2): LoopTool-8B overall 73.4 (atom 86.0, single-turn 76.0, multi-turn 58.0, similar API 74.0, preference 78.0, summary 78.0, special 80.7, agent 43.3); Qwen3-8B 67.1 (80.3 / 68.5 / 52.0 / 70.0 / 58.0 / 70.9 / 78.0 / 34.2); Qwen3-32B 72.2. GPT-4o 81.1 and Kimi-k2 77.4 are higher. Agent score 43.3 is below Qwen3-32B's 46.7 and Kimi's 65.0.
- General benchmarks (Table 6), Qwen3-8B vs LoopTool-8B: MMLU-redux 87.72 / 87.37; IFEval 83.30 / 84.70; LiveCodeBench 42.31 / 46.15; Math-500 91.40 / 92.60; AIME24 60.00 / 70.00; AIME25 56.67 / 66.67. Text says it "matches or surpasses ... on all benchmarks" though MMLU-redux is lower by 0.35.

## 12. Limitations and failure analysis
- Authors' limitations (Limitations section): offline and strictly iterative, "preventing fully online or streaming co-evolution"; experiments mainly on BFCL-v3 and ACEBench "with function-calling tasks and simple binary rewards", leaving open "highly stateful, domain-specific tools", richer rewards and safety constraints.
- Failure profile over iterations (Table 5): syntactic and schema errors 9.2 to 0.5%, parameter 62.1 to 42.4%, reasoning and context 38.7 to 57.1% (columns sum above 100% in Iter 1 and 2, e.g. 9.2+62.1+38.7 = 110%, so categories overlap or are multi-label; not explained).
- Without the loop, static training "quickly saturates", "plateaus by Iteration 2 and declines after Iteration 3" (Sec 5.3.3).
- Over-iteration: gains fall after round 4 (App. B.4).
- Observed noise: App. K Fig. 12 shows a flawed reference (a mangled arguments string) in a case labelled "Correct", so label noise exists even in the examples shown.

## 13. Other details useful for a BFCL v4 / tau2 data generator
- The failure-driven regeneration is cheap: about 6% of training cost per round, and the same 32B model generates and judges (Table 13).
- The loop uses the policy's own greedy prediction as a candidate label. A judge picks between label and prediction instead of regenerating the label (Sec 4.3). Label-wrong cases are common: 767-1129 per round of 18.3k (4-6%).
- "BOTH_WRONG" cases (924-1486 per round, 5-8%) are dropped entirely.
- Rewards are single-step AST match. There is no execution, no state check and no turn-level environment, so the paper offers nothing on BFCL multi-turn state-based scoring or tau2-style dual control. Its multi-turn gains come from per-turn samples with simulated tool outputs.
- The training prompt (Fig. 8) is itself a data-format choice: abstain if no tool fits or a parameter is missing, retry after tool errors, return only the first step of a dependent chain, and no placeholders.
- ToolMatch is strict AST equality, so any alternative valid call counts as wrong; the JGLV judge exists partly to catch these (App. K examples show reversed-parameter labels).
- Only 8B-scale and smaller models were tested; the claim of beating the 32B teacher holds on BFCL-v3 overall and ACEBench overall but not on BFCL multi-turn versus xLAM-2 or ACEBench agent versus Qwen3-32B.
