# AgentScaler (Fang et al.), notes

## 1. Source
- Title: "Towards General Agentic Intelligence via Environment Scaling" (Tongyi Lab, Alibaba). arXiv 2509.13311v1 (16 Sep 2025, 14 pages) AND the ACL version: Findings of ACL 2026, pp. 17610-17621, https://aclanthology.org/2026.findings-acl.872.pdf (12 pages).
- URLs: https://arxiv.org/pdf/2509.13311 ; https://aclanthology.org/2026.findings-acl.872/
- Full text read for both (pdftotext of the saved PDFs, nothing truncated). arXiv v1 has NO appendix. The ACL version adds appendices A (long-horizon analysis), B (Experiment Settings), C (AI use) and an Ethical Considerations section, plus a scaling-law figure. There are no prompts, no graph hyperparameters and no counts in either version. `not found` below means absent from both.

## 2. Goal and claims
- "we scale up environments as a step towards advancing general agentic intelligence" with "(i) how to scale environments in a principled manner, and (ii) how to effectively train agentic capabilities" (Abstract).
- Claims: fully simulated heterogeneous environments built automatically; two-phase SFT; AgentScaler 4B/8B/30B-A3B SOTA among open models under 1T on tau-bench, tau2-bench, ACEBench (Sec 1, Table 1).

## 3. Pipeline (arXiv Sec 2-3; ACL Sec 3-4)
1. Scenario collection: ">30,000 APIs from ToolBench, API-Gen and our internal tool repository" (ACL: "online tool repository"). Filter low-quality APIs, rewrite some descriptions to add explicit input-output specs (citing SynWorld). "constructed tool compositions by systematically exploiting the input-output relationships among APIs". Pool size N "over 30,000" (Sec 2.1). Counts after filtering: not found.
2. Tool dependency graph, then Louvain clustering into domains: M "exceeding 1,000" domains (Sec 2.1).
3. Per domain, an LLM generates a database schema from all tool parameters, then each tool is written as Python code reading/writing that DB (Sec 2.1 "Function Schema Programmatic Materialization"). Which LLM: not found.
4. Task construction: initial DB state from schema ("encouraging as much diversity as possible"), directed walk on the domain tool graph, arguments generated per step, tools actually executed to get the gold final state (Sec 2.2).
5. Simulated user + agent run in the environment; "All simulated trajectories are generated using the open-source model Qwen3-235B-A22B-Thinking" (ACL Sec 4.1). User-simulator prompt: not found.
6. Three-stage filter (below). Counts kept/rejected at each stage: not found. Final dataset size: not found.

## 4. Tools and environments
- Tools from ToolBench (RapidAPI), API-Gen, internal repo. Each env = one domain = a read-write database; "op(func) in {read, write}" (Sec 2). Tools in a domain "typically exhibit structurally similar read-write patterns ... captured by a common database schema".
- Clustering: Louvain community detection on the parameter-similarity graph (Sec 2.1).
- State init: from the domain schema, diverse initial states (how generated: not found). Example in Fig 1 uses placeholders like "project_id_placeholder".
- Claim: generated schemas/code for tau-bench domains showed "a high degree of consistency with the official implementations" by manual inspection (Sec 2.1); no number.

## 5. Dependencies and ordering (central)
- Graph definition, Eq. 1: `E = {(i,j) | sim(phi(P_func_i), phi(P_func_j)) > tau, i != j}`. Nodes are tools. "A tool func consists of a description [D] and a list of parameters P_func. For a pair of tools, we can extract their respective parameter lists and convert them into vector representations phi to compute their cos-similarity. If the similarity exceeds a predefined threshold tau, we consider there to be a dependency relationship."
- Inputs to similarity: the equation uses only the parameter list P. Embedding model for phi: not found. Threshold tau value: not found. Whether the graph is directed at this step: not stated; Sec 2.2 later says "constructing a directed dependency graph" and edge direction rule is not found.
- LLM refinement: "since parameter matching relies solely on vectorization and considers only individual parameter information, the overall inter-tool dependencies may be difficult to capture. Therefore, for tools within a given domain, we further employ an LLM to systematically examine the dependencies between each pair of tools". Pairwise within domain; prompt and how many edges were removed or added: not found.
- Use in generation: "Starting from a randomly selected initial node, we conduct a directed walk until either the maximum execution steps are reached or a node with no outgoing edges is encountered", yielding a "logically coherent tool sequence" (Sec 2.2). Max steps value: not found. Walk is uniform-random as described.
- Use in verification: gold tool sequence + args + gold final DB state, used for filtering (below).
- Ablation of the graph (walk vs random sequence, clustering vs none): none. The ACL version's only scaling ablation is the number of environments (Sec 10).
- Paper's own failure analysis: accuracy falls with number of tool calls (Fig 5 / ACL Fig 6).

## 6. Task and conversation generation
- A task is a "user intent" text built from the sampled tool sequence with generated arguments (Fig 1 shows "You want to start by retrieving ... Then, you intend to ..."). The task is generated top-down from the walk; the gold action sequence is the walk. The prompt that turns a walk into intent text: not found.
- Conversation: simulated user pursues the intent with the agent until "the simulated user deems the task complete" (Sec 3.1). Missing-information or abstention handling: not found. Fig 2 shows the agent asking for email/order info (authentication style as in tau-bench).
- Training example: whole multi-turn trace with tool calls, tool responses and replies, user turns and tool responses masked (Eq. 2).

## 7. Validation and filtering (Sec 3.1)
- "three-stage funnel": (1) validity control: well-formed alternating user/assistant turns, n-gram filter for "severely repetitive reasoning segments"; (2) environment state alignment: keep only trajectories whose final DB equals the gold state; (3) function-calling exact match: for all-read sequences (state check cannot discriminate) require the invoked tools and arguments to exactly match the intent.
- "we do not filter out trajectories in which tool calls return errors" if they still reach the goal ("improve the robustness").
- Dedup, decontamination, overlap analysis with benchmarks: not found. The ACL version only argues ACEBench-en is OOD because ToolBench/API-Gen APIs "are not overlapping with the tool domains or schema structures in ACEBench-en" (Sec 6), no measure.

## 8. Training recipe
- Backbones: Qwen3-Thinking-4B-2507, Qwen3-8B, Qwen3-Thinking-30B-A3B-2507 (Sec 5.1).
- Loss: only tool-call tokens and assistant responses; human turns and tool responses masked (Eq. 2). Reasoning handling: not found.
- Two stages: Stage 1 general domains, "breadth and generality"; Stage 2 vertical domains; ACL: "In our setting, this stage primarily focuses on the tau-Bench and tau2-Bench" (Sec 4.2). Data sizes and mixture per stage: not found.
- Hyperparameters (ACL App. B): 3 epochs, batch size 128, context 32768, learning rate 7e-6 with warm-up, final checkpoint used. Training tool-call format: Qwen3-Hermes (Sec 6).
- No RL (Limitations).

## 9. Evaluation
- tau-bench (retail, airline), tau2-bench (retail, airline, telecom), ACEBench-en (Normal/Special/Agent/Overall) plus ACEBench-zh. pass^1 and pass^k for tau. Decoding (ACL App. B): temperature 0.6, top-p 0.95, top-k 20, vLLM. Number of runs/seeds, user-simulator model: not found. BFCL: not evaluated.
- Baselines are public numbers/closed models plus xLAM-2 and Qwen3 base rows; self-trained vs copied rows not distinguished.

## 10. Ablations
- Two-stage (ACEBench-en, Fig 3): Stage 1 and Stage 2 both beat base Qwen3-30B-A3B-Thinking; Stage 2 further lifts Agent and Overall. Numbers only in a bar chart, not in text.
- Environment-number scaling (ACL Fig 5, ACEBench-en): about 67.2 (0 envs), 70.2 (1,000), 70.5 (2,000), 72.6 (4,000) read from the plot (unverified exact values; x-axis labels 0, 1,000, 2,000, 4,000).
- No ablation on graph, threshold, clustering, filtering stages.

## 11. Results
- Table 1: AgentScaler-30B-A3B retail 70.4 / airline 54.0 (tau); 70.2 / 60.0 / 55.3 (tau2 retail/airline/telecom); ACEBench-en Normal 76.7, Special 82.7, Agent 60.0, Overall 75.7. AgentScaler-4B: 64.3/54.0, 62.3/56.0/48.2, Overall 65.9. AgentScaler-8B: 50.4/42.0, 58.8/44.0/45.4, Overall 67.4.
- Table 2 (ACEBench-zh): 4B overall 65.6 (+21.7), 8B 73.7 (+2.4), 30B-A3B 81.5 (+7.3).
- Fig 4: pass^k decreases with k for both models.

## 12. Limitations
- No RL; only validated at 30B scale (Limitation). Long tool chains hurt accuracy ("clear negative correlation", Fig 5/6).

## 13. Other details for a BFCL v4 / tau2 data generator
- Reported gains on tau2 telecom (55.3 vs 26.3 base) come with Stage 2 focused on tau/tau2 domains, so they are not clean OOD.
- Method is read/write typed tools + exact final-state comparison; the exact-match fallback for read-only tasks is the only check for those.
- Dependency edges come from parameter-name/description embedding similarity, so edges are heuristic and unaudited; no precision numbers.
- Released code repo named in the paper header is Alibaba-NLP/DeepResearch (not verified to contain the env pipeline).
