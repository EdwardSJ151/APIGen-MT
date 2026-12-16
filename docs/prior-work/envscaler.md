# EnvScaler (Song et al.), notes

## 1. Source
- Title: "EnvScaler: Scaling Tool-Interactive Environments for LLM Agent via Programmatic Synthesis" (Song, Chang, Dong, Zhu, Wen, Dou; Renmin University). arXiv 2601.05808v2 (17 Apr 2026, 32 pages); ACL Findings 2026 (https://aclanthology.org/2026.findings-acl.407/, not separately fetched). Code: https://github.com/RUC-NLPIR/EnvScaler (not read).
- Read from the arXiv v2 PDF via pdftotext: complete, 2530 lines, from title through the last appendix table (Table 14), including all prompts (Figs 12-26), the environment example (Example 1, Tables 11-12, Figs 27-28) and both trajectories (Tables 13-14). Nothing truncated. Figures that are charts (Figs 5-11) are read only through their text labels.

## 2. Goal and claims
- "an automated framework for scalable tool-interaction environments via programmatic synthesis" with SkelBuilder (skeletons: "topic mining, logic modeling, and quality evaluation") and ScenGenerator ("multiple task scenarios and rule-based trajectory validation functions for each environment") (Abstract). "we synthesize 191 environments and about 7K scenarios", used for SFT and RL on Qwen3.
- Positions against AgentScaler: it "rel[ies] on pre-collected toolsets or tool documentation, and lack[s] an automated mechanism for assessing environment quality" (Sec 1).

## 3. Pipeline
SkelBuilder (Sec 3, Fig 3):
1. Task-guided env discovery (Sec 3.1): LLM binary-filters an existing task set to keep "domain-specific, stateful" tasks (prompt Fig 12, strict YES/NO), infers an environment description per kept task (Fig 13, choose one at random if several fit), embeds the descriptions and dedups ("retaining one record from groups of highly similar descriptions"). Embedding model, similarity threshold: not found. Task sources: API-Bank and ToolACE "which have high task retention rates" (Sec 3.4). Retention rate, number of tasks, number of descriptions before/after dedup: not found.
2. Executable construction (Sec 3.2): (a) logic planning: state space + constraint rules (Fig 14), then tool operation list split into Information Query and State Change (Fig 15); rules are concatenated with the description to form the env documentation; (b) program modeling: states into TypedDict class with `__init__(config)` (Fig 16), then each operation into a class method (Fig 17: analysis of entities, params, outputs, error/edge cases, rules); (c) assembly into one Python class; AST check, invalid files discarded; AST + regex extracts signatures into the tool interface set.
3. Dual-agent assessment (Sec 3.3): testing agent (no source access) sees tool list + current state and "randomly generates a call request, which may be a positive or a negative test case"; env executes; checking agent sees the tool source, return value and the state diff and judges Pass/Warning/Fail (Fig 3 shows a dashboard). Score Eq. 7 = mean judgement over N rounds.
4. Settings (Sec 3.4): GPT-4.1 and Qwen3-235B-Instruct-2507 for discovery and programming; GPT-4.1-mini and Qwen3-30B-A3B-Instruct-2507 for assessment; N = 100 rounds, threshold 0.85. "From 266 synthetic environments, we selected 191, corresponding to a rejection rate of 28.2%" (App. C.2). Failure causes among failed tests (Claude-4.5-Sonnet classification, Fig 11b): Type Error 31.9%, Attribute Error 25.1%, State Inconsistency 18.1%, Logic Error 15.6%, remainder small (validation missing, exception handling, incomplete implementation).
ScenGenerator (Sec 4, Fig 4):
5. Initial state: LLM writes a JSON config for the class (Fig 20: match types, respect constraints and cross-references, 3-5+ entities per dict, realistic fictional names, mixed IDs).
6. Task: LLM writes a "challenging, scenario-specific task" from state + tool set + rules (Fig 21: realistic, feasible given the state, must modify state, multi-object/multi-condition, clear). Explicitly rejects reverse-from-tool-sequence task creation: "this often yields low-quality tasks, and the existence of multiple valid task solution paths also make the sequence unsuitable as a unique ground-truth" (Sec 4.1).
7. Validation: task -> checklist of "Has ..." items (Fig 22, independent, single boolean each) -> one `check_func(final_state)` per item (Fig 23: IDs/timestamps checked for existence and type only, explicit values matched with ==, must not mutate state).
8. Counts: "around 7K task scenarios" for 191 envs; "Figure 10(e) shows synthesized scenario counts per environment after removing unqualified scenario" (A.4); mean 37.28, median 42 per env. The rule for removing scenarios: not found.
9. Cost (Table 8): per env about $1.02 (1.84M tokens, mostly the 100-round assessment, 0.77 USD); per scenario about $0.064.

## 4. Tools and environments
- Environments are LLM-written Python classes with in-memory state (not derived from any tool collection). Stats over 191 envs (Table 2): 4.58 constraint rules/env; 3.74 level-1 state categories and 21.38 total; 18.58 tools/env (10.44 query, 8.14 state-change). Examples of themes in Fig 10a (HRIS, stock trading, hospital, etc.). Clustering of tools: none; dedup is of env descriptions.
- State init: LLM-generated JSON per scenario (a different state per scenario).
- Env documentation includes the rules text given to the agent (Edoc), tool schema extracted from signatures.

## 5. Dependencies and ordering
- No tool dependency graph, producer/consumer analysis or call-order constraints anywhere in the paper. Ordering appears only as (a) the agent prompt advice "first call query tools ... then use modification tools" (Figs 24-25), (b) in-code rules that make some tools preconditioned on state (e.g. "only when item status is Delivered", Fig 1), and (c) the argument against sequence-based task synthesis in Sec 4.1. Dependency-graph ablation: none. (Checked whole text.)

## 6. Task and conversation generation
- Two settings (Sec 4.3): Non-Conv (full task given as first observation, agent only calls tools, ends with "Task Completed") and Conv (LLM-simulated user, task revealed gradually, ends when user emits "### STOP ###"). User prompt (Fig 26): never repeat the task verbatim, reveal sub-tasks and information in parts, do not add requirements, keep exact names, output "# Thought / # Reply". Simulated user in training data: model not stated; in eval GPT-4.1 ReAct for tau and ACEBench multi-turn (App. B.2).
- Conv agent prompt: ask the user when "essential information" is missing "and it cannot be obtained through the existing tool set" (Fig 25). No separate abstention/missing-function training data: "Performance on Miss-Func does not improve, primarily because the training data lacks samples with missing tool types" (Sec 5.5).
- Example: Tables 13/14 same task in both settings; Table 12 checklist + check functions.

## 7. Validation, filtering, dedup, overlap
- Env filtering: see 3.4 (score >= 0.85). Trajectory filtering for SFT: "We remove trajectories that contain invalid formats or are judged by the LLM as impossible to complete" (App. B.2); counts not found; final about 9K trajectories from 140 envs. Whether SFT keeps only high-reward trajectories: not found (no reward threshold stated for SFT).
- Train-test similarity (Sec 5.3): "we compute the similarity between each synthetic environment and those in BFCL-MT, based on textual embeddings of the environment topic and toolset descriptions". Embedding model, aggregation across the 8 BFCL environments (max/mean), and similarity values: not found. Groups: 50% most similar, 50% least similar, random 50%.
- No explicit decontamination procedure.

## 8. Training recipe
- Qwen3 Thinking mode (1.7B, 4B, 8B). 140 envs for SFT, remaining 51 for RL (Sec 5.1). SFT teacher Qwen3-30B-A3B-Thinking-2507 acting in both Non-Conv and Conv, about 9K trajectories (App. B.2).
- SFT (LlamaFactory): n-round sample split into n sub-samples, only the final round's reasoning and action supervised (`mask_history`) because the Qwen3 template strips earlier reasoning; 3 epochs, lr 1e-6, max length 32K, effective batch 256.
- RL: Reinforce++ in ROLL, Non-Conv only, KL coef 0.1, lr 1e-6, 64 tasks x 8 rollouts per step, up to 200 steps, max trajectory 32K, 4K per generation step.
- Reward (Eq. 10): fraction of check functions returning True on the final state: `reward = (1/K) sum 1[f_ck(S_final)=True]` (partial credit, no format or length reward stated).

## 9. Evaluation
- BFCL-v3 Multi-Turn (800 tasks, 8 envs; Base/Miss-Param/Miss-Func/Long-Context), tau-bench retail and airline (original tau-bench, 175 tasks), ACEBench-Agent EN (50 tasks). Not BFCL v4 or tau2. Temperature 0.7, average of 3 runs; history reasoning removed; each model's own function-calling interface; ACEBench code modified to native function calling; context 64K (App. B.2). Baselines in Table 4 are public-style rows plus Qwen3 bases; self-trained = the "+ EnvScaler" rows.

## 10. Ablations
- Train-test env similarity (Table 5, Qwen3-4B, BFCL-MT overall): base 25.38; full SFT 34.88; top-50% similar 32.00; bottom-50% 32.50; random 50% 31.25. Conclusion: gains "do not primarily depend on direct similarity". Subsets are half the data, so full-vs-half is confounded with size.
- Env count (Fig 7): 0/10/20/50/141 envs; biggest jump 0 to 20; BFCL-MT and ACEBench rise steadily (values only in plot).
- Interaction pattern (Table 6, Qwen3-8B BFCL-MT overall): Non-Conv 35.75, Conv 35.50, Full 37.00. Conv helps Miss-Param (30.50 vs 23.50), Non-Conv helps Base/Long-Context.
- Direct RL without SFT (Table 7): 8B BFCL-MT 28.88 to 37.62; 4B 25.38 to 29.38; 1.7B 9.75 to 12.12.
- Non-thinking SFT vs APIGen/APIGen-MT (Table 10, Qwen3-4B): BFCL-MT 6.88 base, APIGen 6.75, APIGen-MT 3.00, EnvScaler 17.88; tau 20.15, 14.71, 33.93, 18.57.
- Env quality (Fig 9, Claude-4.5-Sonnet, 1-10): tool-program alignment 8.58, functional correctness 8.97, robustness 8.60; scores "align highly with manual judgments" (no agreement statistic found).

## 11. Results (Table 4)
- Qwen3-8B BFCL-MT 28.88 -> 37.00 (SFT) -> 41.88 (SFT+RL); tau 38.19 -> 41.35 -> 44.81; ACEBench-Agent 60.00 -> 71.67 -> 72.50. Qwen3-4B BFCL-MT 25.38 -> 34.88 -> 38.00; tau 33.44 -> 38.20 -> 41.06; ACE 55.28 -> 66.67 -> 70.55. Qwen3-1.7B BFCL-MT 9.75 -> 18.13 -> 23.00; tau 12.50 -> 17.44 -> 16.28; ACE 31.95 -> 43.61 -> 50.00. Averaged SFT gain: BFCL-MT +8.67, tau +4.29, ACE +11.57 (Sec 5.2). Pilot (Table 3): Qwen3-8B 57.78 vs 4B non-think 37.53 on 50 scenarios, so tasks are hard and the checks discriminate (Fig 5 win rates).

## 12. Limitations
- LLM bias in business logic; stateful domain-specific only (no web/search); no latency/network errors; text only; only about 200 envs and 7K scenarios (Limitations). Tau-bench gains small and 1.7B airline drops, attributed to reasoning-heavy rules (Sec 5.2). Small models suffer from noisy rewards in RL.

## 13. Other details for a BFCL v4 / tau2 data generator
- Check functions are generated by an LLM from the task text, so reward quality depends on checklist correctness; no audit of check-function accuracy was found.
- Splitting multi-turn samples into per-round samples (mask_history) is a practical recipe for Qwen3 thinking data.
- SFT data lacks missing-tool cases, which explains zero gain on BFCL Miss-Func; a generator must create them deliberately.
- Task generator is told "must modify state" and "not achievable in a single simple step" (Fig 21), so read-only tasks are absent.
- A 100-round self-test of each environment by a tester plus a source-aware checker is the quality gate; per-env cost about $1.
