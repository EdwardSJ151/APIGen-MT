# Firefly: Illuminating Large-Scale Verified Tool-Call Data Generation from Real APIs

## 1. Source
- Title: "Firefly: Illuminating Large-Scale Verified Tool-Call Data Generation from Real APIs". Authors: Yuxuan Lu, Ziyi Wang, Yingzhou Lu, Yisi Sang, Jiri Gesi, Xianfeng Tang, Yimeng Zhang, Zhenwei Dai, Hui Liu, Hanqing Lu, Chen Luo, Qi He, Benoit Dumoulin, Jing Huang, Dakuo Wang.
- Venue: NeurIPS 2026 (stated on page 1). arXiv:2605.17558 [cs.SE]; v1 17 May 2026, v2 26 Oct 2026, v3 10 Nov 2026.
- Read: arXiv v3 PDF, 23 pages, in full including Appendices A-D and the NeurIPS checklist. Code https://github.com/leoleoasd/firefly-neurips-2026/, data http://firefly.hailab.io/ (not opened).
- The conference (NeurIPS 2026) is as printed in the PDF; I did not verify acceptance elsewhere.

## 2. Goal and claims
- "we first let a strong LLM explore real APIs along graph-guided DAG structures, then synthesize tasks backward from observed outcomes, guaranteeing label correctness by construction" (Abstract).
- Tool graph: "we build a pairwise tool graph and sample sub-DAGs to focus exploration on semantically coherent workflows."
- Simulator: "a retrieval-augmented simulator that caches all exploration results and replays them during training and evaluation".
- Result claim: "5,144 verified tasks spanning 240 servers and 993 tools. A 4B-parameter model trained with GRPO ... matches Claude Sonnet 4.6 on our held-out test set".

## 3. Pipeline, step by step
1. Server collection (3.1.1): scrape Smithery registry with listing queries, prefix enumeration, keyword searches; dedupe; fetch tool definitions and schemas: "approximately 3,000 unique servers, of which roughly 900 expose at least one tool".
2. Server filter (3.1.2): LLM evaluator, four criteria (statelessness, no user authentication, schema clarity, non-triviality); all four required; spot-check only. Result: 240 servers, 993 tools.
3. Tool graph (3.1.3): LLM judges each candidate pair from descriptions and schemas, with confidence high/medium/low. ~83K directed edges (avg 88 successors per tool), 64K medium-or-higher; includes intra- and cross-server edges. Judge model: not found for this step. Pair enumeration (how candidate pairs were chosen) is not described.
4. DAG exploration (3.2.1): start tool with at least two high-confidence successors; a strong LLM builds a tool-call DAG against the live server; each round it is offered a random subset of successors of completed nodes (medium-or-higher); may fan-out, chain, or fan-in; stops at a tool-call budget or when no successors remain. Output D = (V, E_D), V = {(t_k, a_k, r_k)}.
5. Back-chaining task synthesis (3.2.2): LLM selects a subset of nodes, writes a task embedding the inputs, extracts the answer from node outputs; remaining nodes are distractors; produces a JSON answer schema and answer template; varies subsets and phrasing for several tasks per DAG.
6. Task validation (3.2.3): LLM judge on five criteria (verifiability, well-specifiedness, interpretability, realism >= 5/10, difficulty calibration); "filters out approximately half of candidates".
- Counts (Section 4): 9,749 DAG trajectories -> 9,275 candidate tasks -> 5,144 pass; 200 held out as test, 4,944 train. Generation model: Claude Sonnet 4.5 via AWS Bedrock batch; ~23.5B tokens (21.4B in, 2.0B out), ~$47K, ~$9 per verified task (Section 4, Section 7).

## 4. Tools and environments
- Real MCP servers from Smithery; 240 servers, 993 tools; test set alone covers 98 servers and 221 tools. About 38.5% of tasks use tools from multiple servers (Section 4).
- Environment during RL/eval: retrieval-augmented tool-call simulator (3.3.1): stage 1 rule-based retriever on cached (tool, input, output); byte-identical input returns cached output; no similar call -> tool error; else stage 2 LLM returns a cached output, synthesizes a response grounded in retrieved outputs, or rejects with a tool error. Cached calls from the task's own ground-truth trajectory are ranked first.
- Table 1 (124,765 calls over 16 evaluations): exact-cache 33.1%, LLM-selected cache 18.4%, LLM-synthesized 13.8%, LLM rejection 34.7%, retriever rejection 0.0%. "78.9% of the responses reaching the agent are byte-identical replays". 0.65% of synthesized JSON fails to parse (34 of 5,270).
- Only stateless, no-auth servers are kept, so no state initialisation exists.

## 5. Dependencies and ordering
- Central to the method. Tool graph G = (T, E): edge t_i -> t_j means "the output of tool t_i can be transformed into or used as input to tool t_j" (3.1.3); found by an LLM from schemas and descriptions; confidence-labeled; used to (a) pick start tools with >= 2 high-confidence successors, (b) restrict which tools are offered at each exploration round (3.2.1), (c) shape DAGs (fan-out/chain/fan-in). The graph is "a weak semantic prior that leaves the final task open" (Intro).
- Motivation, a pilot anecdote and not an ablation: "In an early pilot without the graph, the exploring LLM sampled tools at random across the full tool space ... essentially all tasks synthesized in that pilot collapsed to single-step lookups" (3.1.3). No numbers are given for the pilot.
- Dependency use in reward: none (binary answer reward). Used in generation only.
- Dependency-graph ablation: not found. No comparison of graph-guided vs random exploration, no edge-confidence ablation, no check of LLM edge accuracy. Human audit (Appendix D) judges tasks, not edges.
- Ground-truth trajectories average 3.0 tool calls (range 1-10) (Section 4).

## 6. Task and conversation generation
- Single-turn only: "each task contains one user message, but solving it requires the agent to plan and execute multiple tool calls" (5.2.2). Limitation 7 states multi-turn is future work.
- No user simulator, no clarification, no abstention or missing-information data: searched, not found (the only mention of abstain is a reference title).
- Training example: task text + tool schemas + answer schema (JSON with named placeholders) + answer template + ground-truth trajectory + cached responses needed for replay. Example: whois comparison of amazon.com and netflix.com with fields first_registered_domain, years_apart (Section 4).
- Difficulty: easy 19.5%, medium 77.0%, hard 3.5%; answer schemas average 4.6 fields; mean realism 7.8/10.

## 7. Validation, filtering, dedup, decontamination
- Server dedup (3.1.1). LLM task judge (5 criteria). Human audit (Appendix D, Table 9): 50 passed + 50 rejected tasks, blind, interleaved. Passed: clarity 84.0%, uniqueness 82.0%, label correctness 80.0%, all three 78.0%, realism 4.50/5; rejected: 64.0 / 66.0 / 72.0, all three 38.0%, realism 4.28. chi-square 16.4, p < 0.001. So 22% of judge-passed tasks still fail at least one criterion.
- Simulator leakage check (3.3.1): in successful trajectories 75.8% of calls exactly match ground truth; in failed trajectories 66.8% of calls deviate majorly.
- Task-level dedup of the 5,144 tasks: not found. Decontamination against Tau2-Bench, MCP-Atlas, MCPMark: not found; no overlap analysis. The authors argue only that gains on those benchmarks "suggest that the model does not merely memorize cached trajectories".

## 8. Training recipe
- Qwen3-4B, starting from Qwen3-4B-Thinking-2507. GRPO with dynamic filtering (DAPO-style): 8 rollouts per prompt, temperature 1.0; prompts with reward 1.0 on all 8 are permanently removed once more than 10 accumulate in a batch; all-fail prompts are kept. 300 steps, global batch 16 (~5 epochs with filtering). lr 1e-6 constant, PPO clip 0.2, KL 0.001, weight decay 0.01, Adam (0.9, 0.98), max response 4096 tokens (Table 5). Slime framework, 16 + 16 GPUs.
- Reward: binary; first field-level exact match to the answer schema, else an LLM judge (Qwen3-30B-A3B-Thinking-2507), which is also the simulator LLM. Appendix C swaps both to Qwen3-235B-A22B or Claude Sonnet 4.5: curve shape preserved, pass@1 shifts -0.96 and +4.2 on average.
- SFT comparison (Appendix B): trajectories from Claude Sonnet 4.5 on training tasks, 4 samples per task, keep correct ones.

## 9. Evaluation
- Firefly test set (200 tasks; pass@k, k in {1,4,8,16}, 16 rollouts per task, offline simulator, LLM judge); Tau2-Bench (Retail, Airline, Telecom); MCP-Atlas; MCPMark (File System, Postgres Easy, Postgres Std). Tau2 version, user simulator model, number of trials and seeds: not found. MCPMark and MCP-Atlas protocol details: not found. No error bars (checklist item 7 answered No).
- Baselines: Claude Haiku 4.5, Sonnet 4.6, Opus 4.7 on the Firefly test set under the same protocol; Toucan-trained models' Tau2 scores are copied from Xu et al. [31] and have different bases (Table 7 note).

## 10. Ablations
- RL vs SFT (Table 6): base 28.1 pass@1; SFT 1 epoch 35.9, 3 epochs 38.5; RL 41.5 (pass@16 43.0 / 53.0 / 56.0 / 57.0).
- Judge/simulator backbone swap (Table 8). Nothing else is ablated: no graph, no simulator-mode, no validation-filter, no data-size ablation.

## 11. Results
- Table 3 (Firefly test, pass@1/4/8/16): Qwen3-4B 28.1/34.9/38.4/43.0; Haiku 4.5 30.0/43.2/48.7/54.0; Sonnet 4.6 42.2/48.3/50.3/53.0; Opus 4.7 44.5/51.7/54.4/57.0; Qwen3-4B + Firefly RL 41.5/49.3/52.8/57.0.
- Table 4: Tau2 Retail 0.491 -> 0.627, Airline 0.365 -> 0.525, Telecom 0.189 -> 0.204; MCP-Atlas 19.4% -> 26.0%; MCPMark FS 40.0 -> 60.0, Postgres Easy 70.0 -> 80.0, Postgres Std 9.5 -> 13.3.
- Table 7: Tau2 avg 45.2 (+10.4 over its base) vs Toucan-Qwen2.5-32B 31.6 (+2.2).

## 12. Limitations (Section 7)
- Only a 4B model. Single-turn only: "Real-world tool-use scenarios often involve multi-turn conversations where the user provides clarifications ... is an important direction for future work." Conservative simulator errors may "narrow the policy toward explored paths" (about 24% of successful-trajectory calls deviate from the cached path and still succeed). Cost ~$47K. Only 240 of ~3,000 servers pass the filters.
- Telecom gain is small (0.189 -> 0.204) and unexplained.

## 13. Other details relevant to a BFCL v4 / tau2 data generator
- The 34.7% LLM-rejection rate in the simulator means a third of off-trajectory calls return errors, which is a design choice that penalizes valid alternative paths.
- Judge-passed tasks still have a 22% failure rate on a human audit, so a generator should not treat an LLM validity judge as ground truth.
- Tau2 gains come from single-turn training; the paper gives no per-domain mechanism, and Telecom barely moves (0.189 -> 0.204). Why is not explained (unverified guess: Telecom's dialogue/state demands, not stated by the authors).
- The paper contrasts itself with APIGen-MT as "simulated", with 5,000 tasks over 28 APIs (Table 2).
