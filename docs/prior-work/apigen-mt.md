# APIGen-MT (arXiv 2504.03601)

## 1. Source
- Title: APIGen-MT: Agentic Pipeline for Multi-Turn Data Generation via Simulated Agent-Human Interplay. Salesforce AI Research. arXiv 2504.03601.
- Read: https://arxiv.org/html/2504.03601 (two fetches), dataset card https://huggingface.co/datasets/Salesforce/APIGen-MT-5k, project page https://apigen-mt.github.io/.
- Caveat: the HTML was read through a summarising fetch tool, not as raw text. The page was reported complete (not truncated). Quotes below are those the tool returned; verbatim status of long quotes is unverified. Prompt texts in Appendix B were seen only as summaries, not in full. Venue: not found (arXiv preprint). No separate code repo: the project page "Code" button points to the HF dataset (project page).

## 2. Goal and claims
- Two-phase framework for "verifiable, diverse multi-turn agent data" (Abstract). Trains xLAM-2-fc-r (1B-70B) and releases 5K trajectories. Claims to beat GPT-4o and Claude 3.5 on tau-bench and BFCL (Abstract).
- Contributions (Sec. 1): agentic pipeline with environment feedback and a review committee; blueprint first, then simulated human-agent trajectories; models on Llama 3.1/3.2 and Qwen 2.5; released data and models.
- Problem formulation (Sec. 3.1): POMDP, action space = tool calls and responses, environment state hidden from user and assistant.

## 3. Pipeline, step by step
Phase 1, blueprint generation (Sec. 3.2.1, 4.1):
1. Context preparation by samplers (Sec. 4.1.1).
2. LLM generator proposes a task configuration: user instruction q, ground-truth actions a_gt, expected outputs o_gt. Prompt (Fig. 8, retail) asks for `<thought>`, `<instruction>`, `<actions>`, `<outputs>` in strict JSON; focuses on database-modifying actions; information requests are answered from user data without tool calls; parameters must be precise and follow policy.
3. Stage 1 action validation (Sec. 4.1.2): format check, execution check (produces a diff_patch of state), policy checks ("translating domain policies into Python unit tests").
4. Stage 2 alignment validation: LLM committee scores Correctness, Completeness, Satisfaction, Creativity, 0/1 each (total 4, Fig. 9), majority vote; each judge also gives reflection and suggested correction; diff_patch should reflect only changes tied to the intent.
5. Stage 3 final semantic review (Fig. 10): accept if average score above "a predefined threshold" (numeric value not found); the reviewer summarises judge feedback into guidance for the generator, without evaluating the task itself.
6. Failures return to the generator as reflection feedback. Max feedback turns: 3 retail, 5 airline.
7. Reverse Task Recombination (Sec. 4.1.3): combine validated tasks sharing a persona, concatenate a_gt and o_gt, rerun policy check, synthesise a combined instruction, revalidate from Stage 2 (Stage 1 skipped). Number of combined tasks: not found.
Phase 2, trajectory collection (Sec. 3.2.2, 4.2, 4.3): simulated user + agent (gpt-4o function calling) interact in the executable environment; keep only reward-1 trajectories (final state vs a_gt, outputs vs o_gt); up to 3 attempts per task, union of unique successes kept (Fig. 4 / Sec. 4.3).
- Models: gpt-4o and DeepSeek V3 for generation, validation and interplay (project page, card).
- Counts: task-config success rate 70% with agentic feedback vs 28% without ("2.5x boost"); trajectory success rate 67%; both Fig. 4. Counts of tasks generated or kept at each stage: not found. How the 5K released trajectories were selected from the collected set: not found. Card: human evaluation of 200 sampled trajectories, 99% success (card; the paper's treatment of this: unverified).

## 4. Tools and environments
- Environments are tau-bench Retail and Airline; 15 read and 13 write APIs in total (Sec. 4.1.1, project page). No new environments built. State initialised from tau-bench domain data (domain data sampler with metadata such as cost and time). Tool clustering: not found.

## 5. Dependencies and ordering
- Each domain's APIs are modelled as a directed dependency graph (nodes = APIs, edges = dependencies) (project page, Sec. 4.1.1). The API sampler performs "random walks through the API dependency graph" to build the tool sequence given to the generator; read vs write APIs sampled separately. Who built the graph (human/LLM): not found. Used in generation only; no use in reward or validation; no ablation on it: not found.

## 6. Task and conversation generation
- Blueprint = (instruction, ground-truth actions, expected outputs) (Sec. 3.2.1). Samplers: API, policy, domain data, persona (PersonaHub), few-shot example; sampling frequency of each is randomly varied per iteration (Sec. 4.1.1).
- User simulator (Fig. 11 rules): one line at a time; reveals only the information needed for the current step; "Do not give away all the intent at once."; "Do not hallucinate information that is not provided in the intent."; stays in character; ends with "###STOP###" when goal is met. Simulator does not know the APIs (Sec. 4.2).
- Best-of-N user (N=4) with self-critique scoring 0-10 (Fig. 12): scores match to task details, accepts normal conversation, penalises unhelpful replies such as "I don't remember".
- Abstention, missing parameters, refusals, policy-violating requests: not discussed (searched in Sec. 4.1-4.3 by tool; not found). Policy checks apply to the blueprint actions only.
- Final example: ShareGPT-like JSON with `conversations` (turn types `human`, `function_call`, `observation`, `gpt`), `system` (domain policy), `tools` (tool descriptions string); file `apigen-mt_5k.json`, 5,000 rows, ~128 MB (card). Stats (Fig. 4): 1-29 turns, ~7 tool calls and ~6 user turns on average; Sec. 4.3 and project page say ~12 turns for GPT-4o (inconsistent definition, unverified).

## 7. Validation, filtering, dedup, decontamination
- Three-stage blueprint validation (above) plus state/output check of trajectories. Dedup, decontamination, benchmark overlap analysis: not found. Note the data is built on tau-bench's own domains, tools and policies (card: "drawn from the tau-bench benchmark"), so overlap with the eval domain is by construction.

## 8. Training recipe
- Filtered behavioural cloning, full fine-tuning, trajectories split at each assistant response, loss on assistant tokens only; joint training with APIGen function-calling data [26] and other agentic data [52, 53] (Sec. 5.1). LLaMA-Factory, DeepSpeed ZeRO-3, FlashAttention 2, bf16, AdamW, at most 3 epochs, one H200 node. Learning rate, batch size, mixture sizes: not found. Thinking/reasoning handling: not found.

## 9. Evaluation
- BFCL v3 (single-turn, multi-turn, multi-step; weighted overall) and tau-bench Retail/Airline (App. A). Table 3 uses 5 trials on Retail. Decoding settings, seeds: not found. pass^k curves (Fig. 6).

## 10. Ablations
- Agentic feedback on/off: 70% vs 28% task-config success (Fig. 4).
- User simulator naive vs BoN, Retail, 5 trials (Table 3): gpt-4o 62.8 avg / 11.1 var -> 67.0 / 2.6; xLAM-2-70b-fc-r 67.1 / 9.7 -> 68.8 / 4.0.
- No ablation of Reverse Task Recombination, dependency graph, or committee design: not found.

## 11. Results
- BFCL v3 (Table 1): xLAM-2-70b-fc-r first overall 78.19%, multi-turn 75.12%; xLAM-2-1b-fc-r multi-turn 43.12%.
- tau-bench (Table 2): xLAM-2-70b-fc-r 56.2 overall (Retail 67.1, Airline 45.2); gpt-4o 52.9; Claude 3.5 Sonnet (new) 60.1; o1 63.9.
- Sec. 5.4 / Fig. 7: tasks split into short/medium/long by tertiles; 70b beats gpt-4o on long tasks, trails Claude, needs more user interactions.

## 12. Limitations (Sec. 6)
- Residual stochasticity of simulated users; failed trajectories discarded (could be contrastive signal); validation compute overhead; future work: more domains, RL.

## 13. Other details relevant to a BFCL v4 / tau2-bench generator
- Blueprint-first means ground truth is known before the dialogue, so verification is state diff + output match, not LLM judging of the conversation.
- Info requests are answered from data without tool calls; only writes are the core of the actions (Fig. 8).
- Domain policy is converted to Python unit tests, an executable check.
- Reflection feedback caps differ per domain (3 vs 5), suggesting harder domains need more retries.
- Licence: cc-by-nc-4.0, research only, part generated with GPT-4 so not for models competing with OpenAI (card).
- Not found: any BFCL-style multi-turn construction (missing-parameter, missing-function, long-context categories).
