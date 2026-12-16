# DIVE: Scaling Diversity in Agentic Task Synthesis for Generalizable Tool Use

## 1. Source
- Title: "DIVE: Scaling Diversity in Agentic Task Synthesis for Generalizable Tool Use". Authors: Aili Chen, Chi Zhang, Junteng Liu, Jiangjie Chen, Chengyu Du, Yunji Li, Ming Zhong, Qin Wang, Zhengmao Zhu, Jiayuan Song, Ke Ji, Junxian He, Pengyu Zhao, Yanghua Xiao (Fudan, MiniMax, HKUST).
- Venue: ICML 2026, PMLR 306 (v306/chen26gj). arXiv: 2603.11076 (submitted 10 Mar 2026).
- Read: the PMLR PDF (24 pages, https://raw.githubusercontent.com/mlresearch/v306/main/assets/chen26gj/chen26gj.pdf) in full, text extracted with pdftotext, including appendices A-F and Tables 4-13. The arXiv PDF (23 pages) was downloaded and spot-checked for the main numbers (114k pool, 3.2k RL, Table 3), which match; not read line by line.
- Extraction artifact: the text of the pipeline figure (Figure 2) is garbled by an overlaid anonymous-submission figure ("Under review ... ICML"). The method text in 3.3 is clean. Figure values are not used from that page.
- Section numbers below are the PMLR paper's.

## 2. Goal and claims
- "We trace this brittleness to insufficient diversity in synthesized tasks." (Abstract). Claim: invert the order, "executing diverse, real-world tools first and reverse-deriving tasks strictly entailed by the resulting traces, thereby providing grounding by construction."
- Two scaling axes: "tool-pool coverage and per-task toolset variety" (Abstract).
- Headline: "Training Qwen3-8B on DIVE data (48k SFT + 3.2k RL) improves by +22 average points across 9 OOD benchmarks and outperforms the strongest 8B baseline by +68%"; "diversity scaling consistently outperforms quantity scaling for OOD generalization, even with 4x less data."
- The abstract says "373 tools"; the Table 1 row for DIVE-Eval says "384 Tools (General + Expert)". Not reconciled in the paper.

## 3. Pipeline, step by step
1. Resource preparation (3.2): three decoupled pools: tools, seeds, exemplars.
2. Per synthesis cycle, sample a configuration C = {T, S, X} (3.3): one seed concept S; a toolset T with |T| in [15, 50] "compatible" with the seed's domain, randomly shuffled (4.1); 3-5 query-only exemplars X.
3. Evidence collection (Eq. 1): a collector agent (Claude-4-Sonnet) runs up to 6 real tool-calling steps per iteration, conditioned on the current query Q_{k-1}, accumulated evidence E_{k-1}, and T. Q_0 = seed.
4. Task derivation (Eq. 2): a task-generator LLM (Claude-4-Sonnet, one reasoning pass) maps (Q_{k-1}, E_k | exemplars) to a query-answer pair; "Base the answer on actual tool results only" (Appendix B.3 prompt). Output format QUERY / ANSWER / REASONING.
5. Loop K=3 collection-derivation iterations per cycle (4.1); round >1 prompt says "Refine the question to be more challenging, specific and realistic using the diverse collected data."
6. Stored task: (Q_K, A_K, T) (Eq. 3). All tool executions are live (4.1).
7. SFT: from a pool of 114k tasks, GPT-OSS-120B teacher rollouts with rejection sampling (accept if final answer matches A) gives 48k trajectories. RL: from a separate 38k tasks, select 3.2k "frontier" tasks (1-5 successes in pass@8 self-sampling).
- Counts at filters: 114k tasks -> 48k accepted trajectories; 38k -> 3.2k RL tasks. Rejection counts beyond that: not found.
- Answer verification (Appendix B.3): Claude-4-Sonnet and DeepSeek-V3.2 as cross-verifiers, "an answer is marked correct only if both models agree. On a 200-sample human audit, verifiers achieved 100% agreement". Judgement labels correct/partial/incorrect.

## 4. Tools and environments
- Tool pool: 373 tools (Table 4): Financial 169 (R 155, P 14), Medical 89, Academic 50, Biological 61 (P 43), General 4 (search, browse, parallel_search, code_execution). Retrieval (R) vs Processing (P) labels per tool. Sources in Table 5 (Tushare, RxNorm, RxClass, Clinical Tables, Semantic Scholar, OpenAlex, Crossref, arXiv, NCBI Entrez, BioPython, TogoWS, Google Search, Python sandbox). Full list Table 6.
- Construction: "Crawl-Validate": crawl public APIs, wrap for tool-calling, label R or P; filter by "unit tests for correctness, concurrency safety, and response consistency" (3.2).
- Seed pool: ~5,000 entity seeds per domain from Wikipedia, PubMed, NCBI, global stock exchanges via LLM extraction (3.2).
- Exemplar pool: 3,000 tasks sampled from 22 benchmarks (Table 7: WebArena, AgentBench, ToolBench, DSBench, BrowseComp, Mind2Web, HotpotQA, GAIA, HLE, FinQA, TAT-QA, PubMedQA, BioASQ, API-Bank, Frames, SciCode, tau-bench, TheAgentCompany, TravelPlanner, LegalAgentBench, HealthBench, MCP-Bench). Only the query text is used, "no execution traces". Note: GAIA, HLE, BrowseComp, tau-bench queries are used as exemplars and are also evaluation benchmarks (see 7).
- Environment state: stateless real APIs; no state initialisation. Grouping: tools clustered only by domain/category (Table 6).

## 5. Dependencies and ordering
- Toolset selection: random, domain-conditioned sampling of 15-50 tools; no dependency graph is used in selection (3.3, 4.1).
- Dependencies appear only as an analysis metric: "unique tool-call graphs capturing tool-reasoning loop dependencies (inferred by Claude-4-Sonnet)" (5.2). Graph topology classes (Appendix D, Table 9): R/P type (PureR, R+P, PureP) x structure (Single, Indep, Chain, Fork, Join, DAG, Mix) x scale bins; 222 theoretical classes; DIVE covers 153 (69%), Gen-DR 65.
- Dependencies are not used in generation or reward. The only ordering mechanism is the iterative loop, where Q_k becomes the basis for the next collection step (3.3 "closed-loop curriculum").
- Ablation on dependency/graph: none. Ablations vary pool size (domains 1->4), data quantity, and toolset variety (see 10). The paper reports that more iterations raise graph diversity (Table 8), but does not ablate dependencies as a cause.

## 6. Task and conversation generation
- Single-turn, final-answer QA over tools; no user simulator, no multi-turn dialogue, no clarification or abstention data. Searched the whole paper for these: not found.
- Example tasks (Appendix A): long, multi-constraint queries with exact-match answers (e.g. UniProt accession Q6A0I4; "Calls: 50 Available: 26 Unique: 9").
- Training example: (Q, A, T) plus teacher trajectory tau = (r_1, a_1, o_1, ..., r_T, a_T, o_T) (3.1), with up to 50 tool-call turns in SFT, 100 in RL.

## 7. Validation, filtering, dedup, decontamination
- Validation: tool unit tests; answer cross-verification by two LLMs; rejection sampling; pass@8 frontier filter for RL.
- Deduplication: not found. Decontamination against evaluation benchmarks: not found. No overlap analysis. L1 eval uses "800 tasks with disjoint seed concepts but the same 373-tool pool" (4.1), so only seeds are disjoint. Exemplars include queries from GAIA, HLE, BrowseComp and tau-bench (Table 7), which are also test sets; the paper does not discuss this.

## 8. Training recipe
- Qwen3-8B. SFT: 300 steps, batch 64, lr 1e-5, max context 65,536, bf16, AdamW (beta 0.9/0.95, eps 1e-8, wd 0.1), cosine, 5% warmup (4.1, Appendix F). Loss masking: not found.
- RL: GRPO, 100 steps, batch 512, lr 5e-6, max context 131,072, up to 100 tool-call turns, group size 8, entropy loss, grad clip 1.0, off-policy filter 12.0, token-level loss (4.1, Appendix F). Reward R = alpha*R_format + R_correct (Eq. 4); R_format penalizes invalid tool calls.
- Format rendering: full ReAct-style trajectory. Thinking handling beyond that: not found.

## 9. Evaluation
- 11 columns in Table 2: DIVE-Eval (L1, 800 tasks), GAIA (103 text-only val), HLE, BrowseComp, xbench-DeepSearch, FinSearchComp T2/T3, Finance Agent Benchmark, MedAgentBench, SWE-bench Verified, Toolathlon.
- Decoding: "temperature = 1 and top-p = 1". Runs: "Toolathlon is averaged over 3 runs; all other benchmarks are averaged over 4 runs." Seeds, confidence intervals: not found.
- Baselines: 8B (WebExplorer-8B, SWE-Dev-8B "our", EnvScaler-8B) and frontier models. Whether rows are self-evaluated or copied: not found.
- Tau-bench and BFCL are not evaluated (tau-bench is only an exemplar source).

## 10. Ablations
- Diversity vs quantity (Fig 3a, Table 11; SFT 300 steps): 12k fixed, pool 1->4 domains (174 -> 373 tools): Toolathlon 0.9 -> 2.9, FAB 14.0 -> 18.0, MAB 38.8 -> 47.6, GAIA 32.0 -> 50.5. Quantity-only (Gen-DR, 2 tools): 12k->48k, GAIA 38.1 -> 47.8 but FAB 5.5 -> 4.7, MAB 22.9 -> 29.7, Toolathlon 0.3 -> 0.3.
- Toolset-variety-only vs pool-expansion+variety (Fig 3b, Table 12): fin only 12k->48k: FAB 14.0 -> 16.5, Toolathlon 0.9 -> 1.5; pool+config to 4 domains 48k: FAB 27.0, Toolathlon 4.7. The paper: "toolset-variant growth is similar under both routes; thus the key difference is whether new tool types/capabilities enter the pool."
- SFT -> RL over 24 domain-expansion paths (Table 13): 1 domain avg 21.3->25.9 (+4.6); 4 domains 29.1->34.8 (+5.6).
- Iterations K (Table 8, 4,000 tasks, GPT-OSS-120B solves): K=1->3 pass rate 66.8 -> 41.2%, calls/task 4.6 -> 10.1, tool coverage 58.2 -> 92.2%, unique tool-call graphs 1,362 -> 3,551.
- No ablation of: exemplars, seed pool, evidence-first vs query-first on the same tools, verification, dependency/graph guidance.

## 11. Results
- Table 2: DIVE-8B (SFT) / (RL) vs Qwen3-8B base: DIVE-Eval 35.4/42.5 vs 13.0; GAIA 49.3/61.2 vs 22.4; BrowseComp 12.9/16.4 vs 1.3; FAB 28.0/34.0 vs 2.0; MAB 50.2/57.3 vs 38.4; SWE 13.2/18.3 vs 10.8; Toolathlon 4.7/8.3 vs 0.9. "+16.2 (SFT) and +22.2 (RL) points per benchmark on average".
- Table 3 (48k SFT, Gen-DR vs DIVE): tools covered 2 vs 373; unique toolsets 1 vs 46,398; unique tool-call graphs 19,442 vs 39,810; avg tool calls per task 15.21 vs 11.11; avg score after SFT 22.51 vs 32.15.
- Specialists transfer poorly (WebExplorer-8B below base on L3).

## 12. Limitations
- No limitations section found. A conflict-of-interest note (MiniMax) exists. Noted failure analyses: none beyond scaling plots.

## 13. Other details relevant to a BFCL v4 / tau2 data generator
- DIVE is final-answer QA with live tools; it is not BFCL-style call matching or tau2-style dialogue. Transfer to tool-calling benchmarks of that form is untested.
- Diversity is reported through structural metrics on trajectories (distinct tool-call graphs, R/P topology classes, tools per task), which could be reused as a measurement even if the generator is blueprint-first.
- Per-task toolsets are 15-50 tools with most unused (Appendix A: 9 of 26 used), i.e. distractor tools are part of the design.
- Answer strings are kept short and unambiguous so verification is deterministic.
