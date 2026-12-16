# PROVE (Synthesize and Reward), prior-work notes

## 1. Source
- Title: "Synthesize and Reward — Reinforcement Learning for Multi-Step Tool Use in Live Environments" (PROVE = Programmatic Rewards On Verified Environments). Abdelaziz, Munawar, Basu, Crouse, Gunasekara, Katrekar, Kapanipathi; IBM Research.
- Venue: arXiv preprint only, arXiv:2606.03892v2 [cs.CL], 3 Jun 2026. CC BY 4.0. URL https://arxiv.org/pdf/2606.03892.
- Read: full PDF text (13 pages incl. references; extracted with pdftotext, all of it read). The v2 PDF has NO appendix: no prompt listings, no per-env tables beyond Table 2, no chain-length statistics. Footnote 1: "Code, the 20 MCP server library (343 tools), synthesized training data, and trained model checkpoints will be released soon." Not released as of reading (unverified; no artifact checked).
- Note: the abstract says 343 tools; Table 2's per-env counts sum to 343 (17+13+10+17+17+40+23+13+11+20+16+15+11+25+20+16+20+12+17+10 = 343). Checked by me.

## 2. Goal and claims
- Three obstacles: "realistic stateful execution environments are costly to build, synthetic training queries are often detached from the server's actual state (so the generated tool calls fail to execute), and recall-based RL rewards incentivize verbose tool-calling patterns" (Abstract).
- Contributions: (1) 20 stateful MCP servers, 343 tools, session-scoped state isolation; (2) state-machine data synthesis grounded in live-sampled server state; (3) five-part programmatic reward with adaptive efficiency penalty. ~13K examples, GRPO, four models. "improvements of up to +10.2, +6.8, and +6.5 points" on BFCL Multi-Turn, tau2-bench, T-Eval (Abstract).
- Claim of less data: "roughly 8x less than concurrent RL pipelines such as AgenticQwen ... and no judge model" (Sec 1).

## 3. Pipeline (Sec 3.2, Fig 2)
Teacher LLM: Gemma-4-31B-it (Sec 3.2 step 3, "LLM Processing"). Steps per environment:
1. Auto-discovered dependency graph (see 5).
2. Live-state sampling (see 4/6).
3. State-machine orchestrator: states "query, turn, tool-execution, response, and continuation". One turn: (1) query generation, sampled from dependency-graph chains, grounded on sampling context, "conditioned on a persona and reference date, and stratified by information level (60% complete, 20% missing-required, 20% minimal)"; (2) LLM processing, validator checks well-formed tool calls, "invalid responses trigger a fallback regeneration"; (3) tool execution on the live MCP server, outcome SUCCESS / PARTIAL-SUCCESS / FAILURE; (4) recovery on failure: retry with corrected params, retry with alternative tool, or give up with fallback explanation; (5) continuation: decision module samples end / follow-up / clarification "using a turn-decay schedule bounded by min_turns=2 and max_turns=3".
4. Robustness knobs: distractor injection 40% (3-8 unrelated tools from other environments added to the candidate set); enum stripping 30%; irrelevance queries 5% ("queries that no available tool can satisfy, training refusal behavior"); missing-function variant: "a subset of tools is hidden after chain selection, producing abstention or clarification examples".
5. Replay validation + dedup (see 7).
- Counts at each filter (generated vs kept vs rejected): not found. Only final counts are given.
- Final data (Sec 3.2 "Training Data"): 13,517 = 10,895 multi-turn MCP conversations across 20 envs + 1,500 clarification trajectories (missing-function variant) + 1,122 external abstention examples (G = empty set): 806 from When2Call + 316 from xLAM-Irrelevance. 10,895+1,500+806+316 = 13,517 (consistent).
- Prompts: purposes only; no prompt text given. Not found.

## 4. Tools and environments (Sec 3.1, Table 2)
- 20 MCP servers, "each running as an independent subprocess communicating over stdio", 10-40 tools each, "OpenAI-compatible function schemas". Same envs used for synthesis and RL. MCPManager handles start/stop/reset; MCPTool wrapper integrates with VERL. Session isolation: "each rollout episode receives a unique session ID". "deterministic reset ensures reproducible initial conditions".
- Table 2 (name: tools): Finance banking 17, trading 13, payments 10; Productivity calendar 17, email 17, filesystem 40; Commerce shopping 23, marketplace 13, retail_chain 11; Travel travel_booking 20, maps 16; Social social_media 15, team_chat 11; IoT iot_devices 25, vehicle 20; Knowledge/CRM crm 16, issue_tracker 20, budget 12; Lifestyle food_delivery 17, video_meeting 10. Counts are "user-visible tool surface (helper/debug tools are hidden)". maps is "mostly stateless lookups".
- How the 20 envs were built: NOT described. Only "adding a new domain requires only implementing an MCP server". Whether hand-written, LLM-written or from existing sources: not found. Initial state/fixtures: not described beyond sampler probing (below). Tool grouping/clustering: none beyond per-env.
- Entity sampling (Sec 3.2 step 2): "a per-environment sampler that probes the live MCP server before query generation: it calls read-only discovery tools (e.g., get_unique_values, search, list) to enumerate real entities, filters them to those with sufficient supporting data (e.g., cities with at least 20 businesses, accounts with non-zero balance), and caches a compact 'sampling context' per environment (refreshed every k conversations)". Context = "real IDs, names, categories, and value ranges", injected with an "anti-hallucination instruction that constrains the LLM to use only entities present in the context". For chain-seeded queries "the sampler additionally returns chain-aligned context: a subset of entities most relevant to the specific tool chain". Value of k, discovery tools per env, filter thresholds beyond the two examples: not found.

## 5. Dependencies and ordering
Previous reader's claims, checked against Sec 3.2 step 1 and Sec 3.3:
- CONFIRMED auto-discovered graph: "the pipeline probes all n^2 tool pairs and asks an LLM to classify each relationship as explicit (output of tool A is a required input of tool B), implicit (A must execute first to establish state), or none. The resulting directed graph is hashed against the tool schema and cached, so the O(n^2) cost is paid once per environment." (Sec 3.2 step 1.) Which LLM does the classification: not found (teacher implied, unverified). Prompt, threshold, edge counts per env, human check: not found.
- CONFIRMED chains of length 2-5: "From this graph we extract length-2 to length-5 tool chains that seed realistic multi-step queries." Extraction algorithm (walk, sampling weights, whether implicit edges count, branching): not found. Number of tasks per chain length: not found.
- CONFIRMED dependency-ordered coverage reward, Eq. 1: Rcoverage = (1/|G|) sum_{g in G} m(g)*o(g), m(g)=1[g matched], o(g)=prod_{(j,g) in E} 1[mu(j) < mu(g)]. G = ground-truth steps, E = dependency edges, mu = position of matched step in the model output. "A model call matches a GT step only if it includes all of the GT call's argument keys". Quote: "covers all ground-truth workflow steps in the correct dependency order". Note: an unmatched predecessor j has no position; handling of that case is not specified (unverified). Where ground-truth steps and edges for RL examples come from (the chains, presumably) is not stated.
- CONFIRMED Jaccard 0.70: "Surviving conversations are deduplicated by Jaccard similarity on tool-call sequences (threshold 0.70)." (Sec 3.2 step 5.) Unit of the sets (tool names vs full calls, n-grams) not stated.
- Reward-term ablation: CONFIRMED (Sec 4.5, Table 5), see 10. NO ablation of the dependency graph, chain length, or of dependency order inside Rcoverage (the "-Rcoverage" row removes the whole term). So the contribution of the dependency graph itself is untested.
- Fig 1 caption repeats "auto-discovered dependency graphs".

## 6. Task and conversation generation
- Queries: from chains + sampled entities + persona + reference date; info level 60/20/20 (complete / missing-required / minimal). Persona list and date logic: not found.
- User simulation for data synthesis: the teacher LLM generates queries and follow-ups; no separate user simulator described for synthesis. For tau2 eval only: Qwen3-VL-235B-A22B-Instruct simulator.
- Turns: data synthesis min 2, max 3 turns; RL rollouts capped at 5 user turns and 10 assistant turns (Sec 4.1).
- Abstention / clarification: irrelevance 5%; missing-function variant gives 1,500 clarification trajectories; external abstention 1,122 (When2Call, xLAM-Irrelevance). Missing-parameter handling is via the 20% missing-required query level (how the expected response is labelled: not found).
- Final training example: a conversation with ground-truth tool-call steps G (and dependency edges E), used as an RL prompt with a reward computed from live execution; not an SFT dialogue. For SFT baseline the same data is used (3 epochs, ms-swift). Exact schema of an example: not found. Tasks per chain length: not found.
- Chain-seeded and non-chain tasks: text says "For chain-seeded queries" implying some queries are not chain-seeded; proportion not found.

## 7. Validation, filtering, dedup, decontamination
- Replay validation: "Each completed conversation is replayed against a freshly reset MCP environment. We count only schema-level and execution errors (not empty-result responses) and discard conversations with error rate above 30%." (Sec 3.2 step 5, Fig 2 "error rate < 30%".) Error rate presumably per conversation over tool calls (unverified). Replay compares errors only, not output equality (not stated either way).
- Provenance check: "sensitive parameters (passwords, tokens) appear only when traceable to prior user turns or tool outputs."
- Dedup: Jaccard 0.70 on tool-call sequences.
- Decontamination / overlap analysis against BFCL, tau2, T-Eval: not found. Note tau2 domains (airline, retail, telecom) differ from the 20 envs, but retail_chain/shopping overlap thematically; no analysis given.

## 8. Training recipe (Sec 4.1, 3.3)
- Models: Qwen3-4B-Instruct-2507, Qwen3-8B, Qwen2.5-7B-Instruct, Granite-4.1-8B-Instruct.
- GRPO via VERL (+vLLM per Fig 1), 8xH100, batch size 16, rollout group size 16, TP 2, max prompt 12,384, max response 16,384, KL coef 0.01, single stage, 350 steps. LR per family: Qwen3-4B 1e-6, Qwen3-8B 5e-8, Qwen2.5-7B 3e-7, Granite 3e-7, chosen from a small sweep {1e-6, 3e-7, 5e-8}. At 1e-6 Qwen2.5/Granite "regress sharply" and Qwen3-8B diverged (Sec 4.2).
- Reward weights for all runs: wval 0.5, wcov 0.5, weff 0.15, wname 0.2, warg 0.1, alpha 0.5, beta 0.5.
- Multi-turn rendering and loss masking: rollouts against live servers; masking details not found. Thinking handling: not found.

### Reward equations (Sec 3.3)
- Validity: per call three graduated levels, equally weighted: (1) function name exists in candidate schema; (2) all required params present with compatible JSON types; (3) live execution succeeds. Averaged over all N model calls. "a call with the correct name but wrong parameters receives ~0.33; correct structure but failed execution receives ~0.66".
- Coverage, Eq. 1 above.
- Efficiency, Eq. 2: R_eff = -alpha * max(0, n_calls - B) / B, B = n_gt + ceil(n_gt * beta). n_gt counts ground-truth calls including parallel calls in a step. Beta=0.5: "a 4-call task has budget B = 6". Only penalises excess.
- Name, Eq. 3: R_name = |{c in C_hat : c.name in GT_names}| / |C_hat| (precision of names, order and args ignored).
- Arg, Eq. 4: R_arg = (1/|M|) sum over (c,g) in M of |{k : c.args[k]=g.args[k]}| / |g.args|, M = pairs aligned by Coverage. "we did not observe similar gains at much higher or much lower weights".
- Abstention (G empty): 1.0 if zero tool calls else 0.0.
- Total, Eq. 5: R = wval Rval + wcov Rcov + weff Reff + wname Rname + warg Rarg.
- Code-side names (Table 5 caption): Rvalidity = Ratomic, Rcoverage = Rorch, Refficiency = Reff.

## 9. Evaluation (Sec 4.1)
- Benchmarks: BFCL Multi-Turn ("Zhong et al., 2025" cited, which in the reference list is ComplexFuncBench, a citation oddity; BFCL version not stated: not found), tau2-bench (airline/retail/telecom, simulator Qwen3-VL-235B-A22B-Instruct), T-Eval (six dims, averaged over JSON and string formats).
- Decoding, seeds, number of runs, variance, confidence intervals: not found. Single run per cell apparently. The paper itself says teacher-ablation differences are "within noise" yet a 6.4-point BFCL drop is reported (Table 7).
- Baselines: base model, SFT on same data (ms-swift, 3 epochs). No public-model rows, no APIGen-MT/xLAM/ToolACE comparison.

## 10. Ablations
Table 5 (Qwen3-4B, 350 steps; BFCL MT Overall / TAU2 avg / T-Eval; delta vs full):
- Full: 29.0 / 28.6 / 78.2
- -Rvalidity: 23.8 (-5.2) / 30.7 (+2.1) / 74.8 (-3.4)
- -Rcoverage: 26.6 (-2.4) / 29.0 (+0.4) / 76.7 (-1.5)
- -Refficiency: 25.0 (-4.0) / 28.5 (-0.1) / 76.5 (-1.6)
- -Rname: 23.0 (-6.0) / 27.8 (-0.8) / 75.8 (-2.4)
- -Rarg: 30.6 (+1.6) / 24.5 (-4.2) / 77.6 (-0.6)
- Efficiency flat (beta=0): 22.4 (-6.6) / 25.5 (-3.1) / 78.6 (+0.4)
Checks of the text claims: "each is responsible for a ~9-point aggregate drop across the three benchmarks" (Sec 3.3, 5). Summing drops: Rname 6.0+0.8+2.4 = 9.2 (ok); beta=0 variant 6.6+3.1-0.4 = 9.3 (ok); but the plain -Refficiency row sums to 5.7, and T-Eval is flat for beta=0. So the ~9 claim for efficiency holds only for the beta=0 variant. Also dropping Rvalidity raises TAU2 (+2.1) and dropping Rarg raises BFCL (+1.6); the paper says Rarg "disproportionately helps" tau2. Single seed, differences of 1-3 points unreliable.
Table 6 (SFT vs PROVE, BFCL MT / tau2 / T-Eval): Qwen3-4B base 18.8/25.0/76.7, SFT 26.2/19.6/74.7, PROVE 29.0/28.6/78.2; Qwen3-8B base 26.0/25.8/78.8, SFT 22.4/11.5/76.3, PROVE 26.9/29.3/80.7; Qwen2.5-7B base 13.1/15.0/66.9, SFT 22.5/15.2/72.2, PROVE 16.8/21.8/73.4; Granite base 33.4/24.9/73.5, SFT 29.0/19.6/75.2, PROVE 33.5/31.3/77.9. SFT regresses tau2 below base on 3 of 4 models. (Text says "11 of 12 cells"; by Table 6, Granite T-Eval SFT 75.2 < 77.9 ok; Qwen2.5-7B BFCL SFT 22.5 > 16.8 is the one lost. Qwen3-8B? all PROVE wins. Consistent.) Note Qwen2.5-7B SFT gives more BFCL MT gain (+9.4) than RL (+3.7).
Table 7 teacher ablation (Gemma-4-31B vs Qwen3-32B teacher): Qwen3-4B 29.0/28.6/78.2 vs 22.6/29.0/76.8; Qwen3-8B 26.9/29.3/80.7 vs 27.1/29.7/79.8.
No ablations on: dependency graph, chain length, replay validation, dedup, distractors, enum stripping, information levels, live vs cached environment, data size.

## 11. Results
Table 1 / Table 3 (BFCL columns: Base, MissParam, MissFunc, LongCtx, Overall), base -> PROVE:
- Qwen3-4B: 23.5/14.5/14.0/23.0/18.8 -> 35.5/18.5/29.0/33.0/29.0 (delta +12.0, +4.0, +15.0, +10.0, +10.2). tau2 Airline/Retail/Telecom/Avg 26.8/35.1/13.2/25.0 -> 28.0/42.1/15.8/28.6.
- Qwen3-8B: 30.5/19.5/31.5/22.5/26.0 -> 34.0/21.5/32.0/20.0/26.9 (+3.5, +2.0, +0.5, -2.5, +0.9). tau2 24.0/28.9/24.6/25.8 -> 30.0/34.2/23.7/29.3.
- Qwen2.5-7B: 17.0/10.0/14.5/11.0/13.1 -> 22.5/13.5/18.0/13.0/16.8 (+5.5, +3.5, +3.5, +2.0, +3.7). tau2 16.0/12.3/16.7/15.0 -> 26.0/16.7/22.8/21.8.
- Granite-4.1-8B: 44.5/26.0/23.5/39.5/33.4 -> 43.0/24.0/30.0/37.0/33.5 (-1.5, -2.0, +6.5, -2.5, +0.1). tau2 8.0/49.1/17.5/24.9 -> 22.0/47.4/24.6/31.3.
- Column-label caution: Table 3's text pairs "MT Base +12.0", "Granite Miss-Function +6.5 ... Base -1.5, Long-Context -2.5", which matches the order Base, MissParam, MissFunc, LongCtx. The text's "Miss Func 14.0 -> 29.0" mapping is consistent. Overall equals the mean of the four subcategories (checked for Qwen3-4B: 18.75 and 29.0).
- Table 1 lists the PROVE values (29.0, 26.9, 16.8, 33.5) in the "BFCL MT" column, not base values.
- T-Eval Table 4 overall base -> PROVE: Qwen3-4B 76.7->78.2, Qwen3-8B 78.8->80.7, Qwen2.5-7B 66.9->73.4, Granite 73.5->77.9. Table 1 lists T-Eval 78.2 etc. (PROVE values) with deltas matching.
- Absolute BFCL MT scores are low-to-modest (Granite 33.5 best); on three of four models the gains are small (+0.1 to +3.7); the headline +10.2 is one model from a low base.
- Training dynamics (Fig 3, 4): Rcov biggest gain, Rval saturates by step 150, Reff shrinks toward zero, Rname improves steadily; Qwen3-8B components flat.

## 12. Limitations stated
- No dedicated limitations section. Stated issues: LR sensitivity (Qwen2.5/Granite regress at 1e-6; Qwen3-8B diverged at launcher default 1e-6); Qwen3-8B flat training; SFT harms tau2. Teacher ablation shows a 6.4-point BFCL drop for Qwen3-4B dismissed as "within noise".
- My observations (not authors'): single seeds; no statistics; no overlap analysis; env construction undocumented; code and data not yet released.

## 13. Details relevant to a BFCL v4 / tau2 data generator
- Entity grounding by probing read-only list/search tools, with a two-example filter for "enough supporting data", cached and refreshed every k conversations, plus anti-hallucination instruction: directly reusable.
- Dependency graph via n^2 LLM pair classification with explicit/implicit/none, cached by schema hash; implicit edges ("must execute first to establish state") are the state-precondition links BFCL/tau2 workflows need.
- Information-level stratification 60/20/20 and missing-function hiding after chain selection are the BFCL miss-param / miss-func analogues; labelling of expected responses not described.
- Robustness knobs rates: distractors 40% (3-8 cross-env tools), enum stripping 30%, irrelevance 5%.
- Replay against a freshly reset env with a 30% error threshold, counting only schema/execution errors and not empty results.
- Reward design (validity levels, order-aware coverage, call-count-based adaptive budget, name precision, value match) is RL-specific; for SFT generation, the coverage-with-order and name/arg matching are usable as validators.
- Not in paper: tasks per chain length, how envs were built, prompts, filter counts, benchmark decontamination, seeds. Do not assume these.
- Quirk: the abstract says "improvements of up to +10.2, +6.8, +6.5" and "two architecture families"; the 13,517-example mixture is 19% non-env data (clarification + external abstention).
