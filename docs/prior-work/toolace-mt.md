# ToolACE-MT: Non-Autoregressive Generation for Agentic Multi-Turn Interaction

## 1. Source
- Title: "ToolACE-MT: Non-Autoregressive Generation for Agentic Multi-Turn Interaction". Authors: Xingshan Zeng, Weiwen Liu, Lingzhi Wang, Liangyou Li, Fei Mi, Yasheng Wang, Lifeng Shang, Xin Jiang, Qun Liu (Huawei, SJTU, HIT Shenzhen).
- Venue: ICLR 2026 ("Published as a conference paper at ICLR 2026"). arXiv:2508.12685; v1 18 Aug 2025, v2 2 Feb 2026, v3 13 Feb 2026.
- Read: arXiv v3 PDF, 12 pages main text plus appendices A-G (to page 24), in full. Figures 4-7 extract as garbled text (font encoding), so values inside those plots are not read except where the text quotes them.

## 2. Goal and claims
- "Existing simulation-based data generation methods for such scenarios rely heavily on costly autoregressive interactions between multiple LLM agents" (Abstract).
- Three stages: "coarse-grained initialization, iterative refinement, and offline verification"; the skeleton is "structurally complete yet semantically coarse".
- Claims: lower cost, controllable complexity and length, global awareness of "the overall task and dependencies between steps" (Intro).

## 3. Pipeline, step by step
1. Task initialization (3.3.1): sample or specify a candidate tool list from a predefined pool. An LLM generates the overall task: m subtasks (m fixed per instance), required tools per subtask, number of steps per subtask. Each new subtask is written as a natural continuation of the completed ones (prompt, Fig 8: "Completed Task"; steps "can be executed sequentially" with "contextual dependency or natural progression"; parallel calls count as one step).
2. Trajectory initialization (3.3.2): per subtask a sub-trajectory is generated "with tool calls and outputs generating in parallel to ensure consistency" given the previous sub-trajectories; all sub-trajectories are concatenated. The user query contains all parameter values; all later observations in a subtask are tool outputs (Fig 9 prompt).
3. Iterative refinement (3.4), alternating until all turns refined or per-type counts reached:
   - Complexity injection by mask-and-extend, four types (Fig 10-13 prompts): clarification (user turn made vague, assistant asks, user answers); tool awareness (assistant says tools cannot meet the need, user supplies a removed tool's description); error simulation (inject a wrong parameter value, tool returns an error with hints, assistant corrects); non-function-calling (chit-chat or open request before a user turn). An injection log records modified turns.
   - Reasonability refinement by mask-and-fill: randomly mask several non-adjacent turns, regenerate with an LLM; turn selection probability decays each time a turn is chosen; an LLM judger compares original vs regenerated continuation (A/B with reasoning, Fig 15) and decides which to keep.
4. Offline verification (3.5): rules (format, executability "when real tools are available", repetition, identifiable hallucination such as unseen IDs) and model checks decomposed into sub-questions answered by separate LLM experts, aggregated.
- Settings (4.1): 8,000 training instances; subtasks sampled from [2, 5], each with [1, 6] steps; 1-3 different injection types per instance; up to 5 reasonability refinements; generator GPT-4o-2024-11-20 (same pool, LLM, and verification as the MAS baseline, which follows Wang et al. 2025).
- Pass rate at verification: 72.3% (ToolACE-MT, GPT-4o) vs 61.1% (MAS); 48.7% with GPT-4o-mini (Table 5). Per-failure shares in Table 9 below.

## 4. Tools and environments
- Tool pool: "we curate both actual and simulated tools from prior work Qin et al. (2024); Liu et al. (2025)" plus handcrafted initial task examples (3.3.1). Pool size, domains, tool counts per instance: only the average is given (8.4 tools per dialogue, Table 1). No environment or state; tool outputs are LLM-written; executability is checked only when real tools exist.
- Tool-awareness injection removes a tool from the candidate list and lets the user re-supply it.

## 5. Dependencies and ordering
- Dependencies are handled inside the task text and the prompts, not by a graph. The task generator is instructed that the N steps "should exhibit contextual dependency or natural progression" and each subtask continues from completed ones (Fig 8). The initial trajectory is generated whole so the assistant has "global context, i.e. the overall task and dependencies between steps" (Intro).
- Number of dependent vs parallel steps per subtask is controlled only by the sampled step count [1, 6]. No dependency graph, no producer/consumer constraint, no precondition checking. No dependency ablation.
- The model-verification failure table lists "Tool Chosen/Ordering" at 21% of model-based failures (Table 9), the only place ordering errors are quantified.

## 6. Task and conversation generation
- Conversations are generated whole (non-autoregressive at turn level), with the user, assistant, tool turns written by the same LLM, no user simulator in the loop. Problem formulation as POMDP (3.1); a conversation may carry several tasks issued incrementally.
- Clarification / missing information: generated by the clarification injection (Fig 10 prompt: modify the user turn "to make it a vague question or omit necessary information"; add an assistant question; add a user answer). Abstention / unsupported tools: generated by the tool-awareness injection. Irrelevance-style abstention in the BFCL sense: not separately generated (not found).
- Final example (Appendix F): system prompt with tool list; user asks to book a flight for next Tuesday; assistant asks the departure city; user answers; assistant calls get_curr_date and get_curr_weekday in parallel; then book_flight; then final summary.
- Statistics (Table 1, MAS vs ToolACE-MT): tools/dialogue 8.8 vs 8.4; turns 28.0 vs 23.7; user turns 5.8 vs 3.4; call turns 8.7 vs 8.5; calls per user turn 2.3 vs 3.7; semantic similarity 65.23 vs 68.34; entailment rate 43.60 vs 50.71; entropy 7.92 vs 9.28; Distinct-3 0.319 vs 0.357.

## 7. Validation, filtering, dedup, decontamination
- Verification as in 3. Failure analysis (Appendix E, Table 9), top three: rule-based Parameter Hallucination 51%, No Tool Calling 18%, Conversation Role Misordering 11%; model-based Parameter Extraction 23%, Tool Chosen/Ordering 21%, Parameter Format Compliance 16%.
- Deduplication: not found. Decontamination against BFCL, tau-bench, ACEBench: not found. Tau-bench Airline anomaly is discussed (empty-action tasks), not contamination.
- Quality metrics are automatic (SS, EnR, entropy, Distinct-3), no human audit.

## 8. Training recipe
- LLaMA3.1-8B-Instruct main; also Qwen2.5-Instruct 0.5B-7B and Qwen3-8B (no-thinking). LoRA rank 16 alpha 32, all modules; global batch 64, lr 1e-4, cosine, warmup 0.1; hyperparameters selected on a development set (Table 6 ranges). Training framework LLaMA-Factory. Epochs, loss masking, rendering of the multi-turn dialogue (full vs per-step): not found. SFT only; no RL.

## 9. Evaluation
- BFCL-v3 (leaderboard of 2025-08-26), tau-bench (Retail, Airline, pass@1), ACEBench En (Multi-turn and Agent categories; full table in Appendix C). BFCL v4 and tau2: not evaluated. Decoding, seeds, number of runs, variance: not found. Public-model rows appear to be leaderboard numbers; MAS and ablation rows are self-trained.

## 10. Ablations
- Remove stages (Table 2, BFCL-v3 multi-turn overall / overall): full 40.25 / 65.41; minus offline verification 32.50 / 63.01; minus iterative refinement as well 20.88 / 52.10. tau-bench avg 20.6 / 14.3 / 7.8; ACEBench MT 51.0 / 44.0 / 34.0.
- Refinement time scaling (Fig 5, text 4.5): with few refinements the verified vs unverified gap is about 5%; it falls below 2% after 15 iterations and never vanishes at 30.
- Generator model (Table 5): GPT-4o-mini lowers pass rate to 48.7% and BFCL average to 60.13 vs 65.41. LLaMA3.1-8B "failed to produce valid instances in most of time".
- Other-data comparison (Table 8, same training): + ToolACE-10k multi-turn 8.6; + Toucan-1.5M (8k sample) 15.0; + ToolDial-9k 12.3; + MAS 31.4; + ToolACE-MT 40.3.
- Not ablated: tool-list sampling, subtask count, each injection type separately, dependency structure.

## 11. Results
- Table 2: BFCL-v3 multi-turn 40.25 vs MAS 31.38 vs base 9.25 (Llama3.1-70B 12.50; GPT-4o 50.00); subcategories Base 57.50, Miss Func 31.50, Miss Param 34.00, Long Context 38.00. Single-turn non-live 84.94 (base 84.21), relevance 77.78, irrelevance 72.83 (MAS 90.11, base 48.82). Overall 65.41 vs MAS 64.17.
- Table 4 tau-bench: Retail 25.2, Airline 16.0 (base 26.0* anomaly), avg 20.6 vs MAS 15.9. Table 3 ACEBench: MT 51.0, Agent EA 8.4, PA 34.0.
- Cost (Table 5, 8,000 samples): MAS 275k calls, $1,737; ToolACE-MT 188k calls, $1,380; mini 394k calls, $148.
- Task completion: successful tau-bench dialogues average 13.7 assistant turns vs 15.4 for MAS (4.4).

## 12. Limitations
- No limitations section found. The authors note that live single-turn BFCL improves less than MAS because models trained on multi-turn data prefer clarifying questions on ambiguous queries; that Qwen models gain less (saturation); and that tau-bench Airline is unreliable ("several instances define empty actions as the correct responses").
- Observation from Table 2: irrelevance on BFCL drops vs MAS (72.83 vs 90.11) though it is above base (48.82); relevance 77.78 equals base and exceeds MAS (72.22). The paper does not explain the irrelevance drop (unverified guess: no dedicated irrelevance data).

## 13. Other details relevant to a BFCL v4 / tau2 data generator
- Whole-trajectory generation makes length and complexity controllable (subtask and step counts, injection types) and cheaper per valid sample at GPT-4o quality.
- Rule-checkable problems dominate rejection (parameter hallucination 51%): a generator that grounds every argument value in an earlier user turn or tool output removes the largest failure class.
- The authors flag tau-bench's empty-action tasks (Zhu et al. 2025): an untrained base model scores 26% on Airline by emitting no valid call, so abstention-style tau tasks reward doing nothing.
