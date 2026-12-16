# Grafting and Fathoming (EMNLP 2026 main 305)

## 1. Source
- Title: "From Agent Skills to Executable Environments: Frontier-Targeted Training for Tool-Use LLMs". Zhang, Huangfu, Yao, Wei, Han, Wu, Zhao, He, Fan. EMNLP 2026 main, pp. 7026-7050.
- Version read: PDF from https://aclanthology.org/2026.emnlp-main.305.pdf (25 pages, text-extracted with pdftotext; WebFetch alone returned binary, so the saved PDF was converted). Full text read including appendices A-M, Tables 1-19 and limitations/ethics. Figures (1-6) are only readable through captions.
- Official artifacts: https://github.com/zhangdw156/grafting_and_fathoming (README only; says code is in https://github.com/zhangdw156/grafting). The grafting repo listing shows `src/`, `repro/`, `tests/probe/`; reward in `repro/verl/fathom_reward.py` (`compute_score`); probe export uses `probe.export --hard 0.1 --seed 42` to write `results/probe/train.jsonl`. Source code and skill files were NOT opened (unverified beyond the listing). Released: code, GROVE-500, GROVE-5K, FATHOM-12K (abstract).

## 2. Goal and claims
- Skills (workflow spec + scripts) as seeds for executable stateful tool environments (Grafting); iterative GRPO on frontier-near trajectory slices (Fathoming) (Abstract, S1).
- "BFCLv4 multi-turn accuracy rises from 22.0 to 39.7 (+17.7 points), and ComplexFuncBench per-call accuracy rises from 49.6 to 61.6 (+12.0 points)" (Abstract). Model: Qwen3-4B-Instruct-2507 -> FATHOM-4B.
- GROVE-5K: 5,101 executable environments, synthesis artifact only, not used for training (S4.1).

## 3. Pipeline
Two stages connected only by the verified pool T (S3).
1. Seed skills (S3.1.1): crawl public skills from GitHub via aggregator indices, drop sensitive content, keep only skills shipping a `scripts/` directory. 148,134 public skills -> 28,954 script-backed (Table 4).
2. Environment synthesis (S3.1.2, App. G): a coding-agent harness (Claude Code with Claude Opus 4.6, Codex with GPT-5.4; "mixed worker pool", S4.1) in a sandbox, phases access/design/write/self-test. Admitted only if no rejection written, VIABILITY.json not rejecting, all seven files present and `uv run pytest` on tests/test_runtime.py passes (App. G). 8,059 attempts -> 5,101 admitted (63.3%).
3. Task generation (S3.1.3, App. H): generation agent emits task.json with demand, world_setup SQL, user_agent_config (role, personality, knowledge_boundary), rule. Discards ungrounded, unsolvable, ambiguous, duplicate tasks before simulation. Runner post-validates JSON fields.
4. Simulation: user LLM and assistant LLM dialogue on session-local copy of world.db; tool calls dispatched to deterministic backend (App. I). The simulation models are not named in the text (not found).
5. Validation: separate agent replays recorded tool calls on a fresh DB copy, checks demand fulfilled, assistant grounded, user consistent; verdict recomputed by runner from the three booleans and issue list (App. J).
6. Environment evolution (S3.1.4, App. K): smoke batch routes each env to fix / pass / enrich. After evolution the env is re-assessed; if zero accepted trajectories or any INTERNAL_ERROR remains, backup restored and env marked failed.
7. Training data (App. B): 500 envs, one evolution round, 30 tasks per env = 15,000 tasks; 14,995 evaluable; 12,745 verified (85.0%).

Counts (Table 4): see section 7 for rejection numbers. Token costs (Table 10): env synthesis accepted skill 4.16M total tokens avg (rejected 344K); task gen 414K per task; simulation 153K per task; validation 862K per task; fix/enrich 1.70M per env. Extrapolated 5,101 x 4.16M ~ 21.2B tokens; trajectories 500x30x(414K+153K+862K) ~ 21.4B (App. F).

## 4. Tools and environments
- Environment e = (S,R,W,Q): spec/ (ENVIRONMENT.md, tools.jsonl, tool_graph.json), runtime/backend.py, world/ (schema.sql, world.db SQLite), tests/test_runtime.py (App. A.1).
- Envs are newly generated from the skill; no runtime dependency on source files. Entry-prompt constraints (App. G, Table 11): all state in SQLite; deterministic EnvironmentBackend; unified envelopes `{"success": true, "data": ...}` / `{"success": false, "error": {"code","message"}}`; "at least 12 tools"; only query and mutation categories; no randomness/network; TTL-based auth; masked sensitive data; CRUD completeness; conversational ID discoverability; English only.
- GROVE-5K stats (S4.4): median 25 tools (range 14-57), 9 tables (3-27), 887 backend lines (450-2,478); 130,985 tools; 14 first-tier domains, 50+ sub-domains; largest domain AI Agents & Autonomy 15.9%.
- State init: world.db prepopulated; per-task world_setup SQL applied on a session copy; auth token via session table (travel_booking example, 19 tools).
- Tool grouping: none beyond domain clustering by embeddings (S4.4).
- Diversity (App. L): text-embedding-3-small, FAISS top-50 cosine graph, connected components at tau=0.85 -> 83,350 effective tools of 130,985; log-log slope 0.94-0.98 for tau 0.80/0.85/0.90; per-env marginal +15.6 at N=2,000->5,101; Vendi score saturates ~118.4 of 1,536 dims. tau=0.85 chosen as tightest that merges near-duplicates without fusing pause_trading/resume_trading (merged at 0.80).

## 5. Dependencies and ordering
Heavily used, in generation only (not in reward).
- Built by the environment-synthesis worker via mounted skill `tool-graph-design` (Table 12): "Builds spec/tool_graph.json. It creates one node per tool with category, read tables, and write tables, then adds data_dependency and state_precondition edges so downstream task generation can sample grounded multi-step workflows." So the LLM coding agent authors the graph, from the same tables it designs; edges are of two types only.
- Edge format (App. A.1): `{"from":"authenticate_travel","to":"book_flight","type":"state_precondition","via":"access_token"}`; `{"from":"get_flight_cost","to":"book_flight","type":"data_dependency","via":"travel_cost"}`. Example: authenticate_travel must precede book_flight because it provides an access_token.
- Consistency: `quality-validation` skill checks "tool graph and schema consistency"; `contract-alignment` repair authority order is tool definitions, schema, backend, then tool graph (Table 19). Package tests include "representative multi-step workflows drawn from tool_graph.json" (App. A.1).
- Consumed by task generation (Table 13, 14): optional "Target subgraph" module, emitted when tool_graph.json exists: "A programmatic sampler selects mutation anchors and predecessor query tools; the prompt states that the task must exercise the listed mutation tools and use the listed query tools as the discovery path, with data-flow edges shown explicitly." Skill `tool-graph-exploration` reads tool_graph.json, tools.jsonl, tasks.sqlite3, identifies mutation anchors, prerequisite query tools, data-dependency edges and existing coverage, "samples under-covered subgraphs adapted to the current rule". The runner records a sampled subgraph fingerprint per task in tasks.sqlite3 (App. H). The subgraph constraint goes into the worker prompt but is not stored in task.json (App. A.2) although S3.1.3 says a task includes "an expected tool subgraph".
- Sampler algorithm details (sampling probabilities, depth, number of anchors): not found.
- Variation round: when a (rule, subgraph) combination already produced tasks, require varying at least two of target entities, persona, business scenario, world_setup (Table 13). Duplicate check uses mutation-tool overlap plus semantic similarity (task-pool-conflict-check); high-volume mode flags a conflict only if mutation tools and core scenario are both essentially identical.
- Solvability: `task-solvability-check` traces the chain from user-known information to required tool arguments, rejects deadlocks where the user lacks an ID or lookup path (Table 14).
- No ablation of the graph. No dependency use in reward or Fathoming.

## 6. Task and conversation generation
- Five rule modes sampled per task: normal, miss_func, miss_param, error_recovery, long_context (Table 13); they map onto BFCL multi-turn categories (base, missing function, missing parameter, long context) plus error recovery. Mode proportions: not found.
- Demand is a single complex goal, not prescribed tool steps; user persona with explicit knowledge boundary.
- User simulator (App. I.1): reveals info gradually ("Do NOT list all your requests upfront"), 1-3 sentences, ends with `[DONE]`, no tool names or parameter names. Role inversion of chat turns. Assistant prompt (App. I.3): tool-first, must call discovery/list tools, ask a short clarification when a required parameter is missing, do not guess defaults, state when tools cannot do the request, grounding policy for numbers.
- Final example: alternating user/assistant turns, assistant turns with `<tool_call>` JSON, tool results in the envelope format, final assistant text (App. A.3). Max turns per dialogue: not found.

## 7. Validation, filtering, overlap
- Environment rejections (Table 4, of 2,958 rejected = 8,059-5,101): external/live dependency or file I/O 2,094 (70.8%); duplicate 630 (21.3%); timeout/no output 131 (4.4%); other viability failure 59 (2.0%); missing contract files 37 (1.3%); runtime-test failure 7 (0.2%). Percentages sum to 100% of 2,958. Viability hard rejects: external binaries, live credentials, real-time data, mixed runtimes, event-driven interfaces, file-backed state, missing scripts (Table 12).
- Trajectories: 14,995 evaluable -> 12,745 verified. 2,250 non-retained; overlapping flags: unfulfilled demand 1,931, assistant hallucination 1,201, user drift 184 (App. B). Issue types seen: text_hallucination, demand_not_fulfilled, assistant_hallucination, user_drift (S3.1.3, A.3). 15,000 -> 14,995: 5 not evaluable.
- Human review: 50 envs, 50 trajectories; all envs passed, all tool calls correct, 4 trajectories had minor assistant-message hallucinations (Limitations).
- Overlap analysis (Table 5, App. B): the table and caption are the only description; no prose method section found. Caption: "Function names and prompts are normalized before matching; strict-schema matches additionally require identical parameter schemas. Semantic similarity is the maximum cosine similarity against 1,500 sampled training tasks."
  - BFCLv4 multi-turn: domain/env matches 0; function-name overlaps 15; strict-schema overlaps 1; exact-prompt matches 0/415; max semantic similarity 0.723.
  - ComplexFuncBench: 0; 1; 0; 0/1,000; 0.486.
  - Embedding model for the semantic similarity, and what is embedded (task demand vs. prompt): not found. No removal of overlapping items is described; no decontamination step is stated.

## 8. Training recipe
- Base: Qwen3-4B-Instruct-2507. GRPO via veRL config (reward file name from repo). Table 7: AdamW, lr 2e-6, no warmup, constant schedule, batch 128, group size G=16, KL coefficient 0.001, 1 epoch, max sequence length 30,720.
- Two rounds: round 1 selects 7,388 slices; round 2 starts from the round-1 checkpoint, re-probes the same pool, selects 3,616. About 87 update steps, ~30 min per step on 8 H20, ~44 h wall, ~350 GPU-hours (App. F).
- Slicing rule (S3.2): for a trajectory with N(tau) tool calls, every depth d in 1..N counted from the end gives a slice (F_tau, ctx_{tau,d}, y_{tau,d}): ctx is the dialogue history (user and assistant messages, tool calls, tool observations) before the held-out call; y is the ground-truth tool call (the "call-count" score Scnt implies y can hold several calls in one assistant turn, so a position may be a turn; the paper says "single held-out tool call" but also compares sequences y-hat vs y; ambiguous). The full dialogue is not rendered as one target; each slice is a single-step prompt with the tool set F.
- Probing: K=8 samples at temperature 1.0, pass rate p (order-agnostic match to y) and format rate q. Buckets (Eq. 1): too_easy p >= 7/8; effective 0 < p < 7/8; hard p=0 and q>0; too_hard p=0 and q=0. Keep all effective plus 10% of hard (S4.1); drop too_easy and too_hard.
- Reward (Eq. 2-3): R~ = 0.10 Ffmt + 0.30 Sname + 0.25 Skey + 0.25 Sval + 0.10 Scnt - Pextra - Pinvalid - Pdup; final R = 1 if canonical predicted sequence equals ground truth, else clip[0,1](0.5 R~) (so a non-exact answer is capped at 0.5). Skey = argument-key Jaccard; Sval = canonicalized value similarity; Scnt = max(0, 1-|n-m|/max(m,1)). Penalties: Pextra = min(0.20, 0.04 n_extra) for calls matching no ground truth; Pinvalid = min(0.20, 0.10 n_malformed); Pdup = min(0.15, 0.05 n_dup). Canonicalization: sort dict keys recursively, sort list elements by JSON serialization, lowercase/collapse whitespace/strip strings. Weights are heuristic, no sweep (App. C).
- Thinking handling: not found (Instruct model, `<tool_call>` format).
- Frontier dynamics (App. D, Table 8; 1,000-trajectory subset, 7,567 pairs): too_easy 62.7/75.7/76.5%; effective 5.0/2.6/3.5%; hard 26.4/21.2/19.9%; too_hard 5.8/0.5/0.1% (base/round1/round2). 75% of initially effective pairs become too_easy; 38% of initially hard pairs enter effective or too_easy.

## 9. Evaluation
- BFCLv4 multi-turn (Base, Miss Func, Miss Param, Long Context), five-run means; leaderboard rows from official site snapshot 2026-04-12. ComplexFuncBench (per-call accuracy, task success, 5 domains), external rows from Zhong et al. 2025. Neither is in training. Decoding settings for evaluation: not found. Own base re-evaluated locally (22.00 vs official 22.12).

## 10. Ablations (Table 3, BFCLv4 MT overall; Base/MissF/MissP/Long)
- Base model 22.00 (26.3/20.7/16.6/24.4).
- Random-depth GRPO 21.65; last-depth GRPO 24.28; frontier SFT (R1) 26.00; frontier GRPO (R1) 36.45 (48.2/30.7/26.4/40.5).
- Iterative: round 1 36.45; round 2 39.70 (56.8/27.6/27.9/46.5).
- Source-env scaling: 0 env 22.00; 50 env 23.65; 100 env 30.77; 200 env 34.15; 500 env 36.45 (round 1 data).
- No-call augmentation (App. E, Table 9): +300 refusal/clarification targets in round 2: overall 37.7 (-2.0), Base 51.1 (-5.7), MissFunc 31.7 (+4.1), MissParam 27.1 (-0.8), Long 40.7 (-5.8).
- No ablation of the tool graph, rule modes, evolution step, user-simulator, or validation agent.

## 11. Results
- Table 1: FATHOM-4B 39.70 overall (Base 56.8, MissF 27.6, MissP 27.9, Long 46.5) vs GPT-4.1 38.88, Qwen3-8B 41.75, xLAM-2-3b-fc-r 58.38, Claude-Opus-4.5 68.38. Table 2: 49.62 -> 61.64 per-call; task success 0.9 -> 0.7.
- Table 6: comparison to APIGen-MT, ToolACE, ToolMind, TOUCAN (different bases and BFCL versions).

## 12. Limitations (stated)
- Training used only the 500-env run; GROVE-5K not trained on (compute). No matched comparison with other synthesis methods. Positive-only signal biases toward calling tools; refusal/clarification not optimized (Missing Function drops 27.6 vs round 1 30.7). Single target model; thresholds 7/8 and 10% untuned. Task success rate near floor.

## 13. Details relevant to a BFCL v4 / tau2 generator
- Training positions are single tool calls at every depth from the end, so BFCL-like multi-turn skill is learnt from one-step prompts; Base and Long Context gain most, Miss Func regresses.
- Rule mode names (miss_func, miss_param, long_context) copy BFCL categories directly; the user's explicit "knowledge boundary" drives miss_param tasks.
- Validation agent replays with token substitution for auth tokens (trajectory-replay skill, Table 17) and checks claims against DB state; user-consistency check treats assistant-revealed info as newly known to the user.
- Overlap check is name-level, schema-level, prompt-exact and one embedding cosine; BFCL had 15 function-name overlaps and one strict-schema match, no removal reported.
- Environment minimum 12 tools but GROVE median 25; envs use only SQLite, query/mutation categories, no refusal tools.
