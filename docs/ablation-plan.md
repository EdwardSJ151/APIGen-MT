# Ablation and experiment plan (DRAFT)

Status: draft written 2026-12-16 from design discussions and the prior-work notes. Nothing here is implemented: the graph-driven generation path is not wired, and no arm has been generated or trained. Claims taken from papers come from `docs/prior-work/*.md`, which are subagent readings that have NOT been checked against the papers. GRPO is out of scope; everything below is SFT on Qwen3.5-4B.

## 1. Question

Does execution-verified tool-dependency information in the data generator improve a small model on BFCL v4 and tau2-bench, and where?

Dependency graphs are used by several generators but no paper read so far ablates them (APIGen-MT: random walks over an API dependency graph, `prior-work/apigen-mt.md`; PROVE: LLM-labelled tool pairs, `prove.md`; Grafting: coding-agent-written graph, `grafting-fathoming.md`; AgentScaler: parameter-similarity graph plus LLM check, `agentscaler.md`; Firefly: LLM-judged pairwise graph, `firefly.md`). Ours is built by execution (probe edges, replay-verified recipes, d4 skeletons).

## 2. What the graphs give us (measured, 62 envs, 11,370 eligible tools)

- 73% (8,280) of tools are callable in one step on the seeded world.
- 27% (3,090) need setup first; 96% of those (2,967) have a write in the setup.
- Those 3,090 include 1,925 of 5,516 write tools (35%).
- Only 6% of tools have a chain of three or more calls; longer tasks come from merging skeletons.
- Share needing setup differs by env: Jira 44% (54% of writes), Duffel 43% (47%), Letta 43% (56%), Redis 41% (30%), Stripe 36% (46%), Medusa 35% (50%), Zulip 31% (36%), Nextcloud 16% (35%), Column 14% (20%), Alpaca 13% (47%), Mem0 12% (22%), Smartcar 0% (5%).
- Caveat: these shares depend on our seeded worlds; a richer world would already hold some missing objects.

## 3. Arms (core, all Qwen3.5-4B, SFT)

| Arm | Tools visible | Clusters | Graph information given to the generator |
|---|---|---|---|
| A (graph) | all | graph-aware (v1.4, current) | skeleton spine, "only works after" hints, verified example calls |
| B (no dependents) | only tools callable on the seeded world (about 8,280) | graph-free | none |
| C (dependents, no graph) | all | graph-free | none for dependents (schema and description only); up to 3 repair rounds from execution feedback |

Contrasts: B vs C measures tool coverage; C vs A measures the graph bundle (menus + spine + hints + examples). A vs B is the overall effect.

Cluster sets: clusters read probe edges and chain length, so one shared set would leak graph signal into B and C. Rebuilding with edges zeroed gave a mean best-match menu overlap with the graph-aware clusters of only 0.47 to 0.67 (Zulip 0.52, Jira 0.53, Letta 0.53, Duffel 0.67, Nextcloud 0.47, Smartcar 0.47). So B and C use a separate graph-free set: edges removed, always-on tools chosen by a name rule, quotas without chain length. Both sets are frozen before generation (script in the scratchpad, `cluster_ablate.py`, to be moved into the repo).

B builds its menus over the callable tools only; it does not delete tools from finished menus.

Equalised across arms: menu cap (40) and menu-size distribution (B is topped up from other independent tools), always-on count, accepted samples per env, personas, teacher, seeds, turn and call targets. Generate until accepted counts match.

Manipulation check: report per arm the share of accepted samples that call a dependent tool. Risk: C collapses into B if the teacher cannot use dependents without a spine.

Optional fourth arm: graph-free menus plus the spine, to separate menus from the spine. Cheap (the graph-free clusters already exist).

## 4. Secondary and supporting runs

| Run | Purpose | Status |
|---|---|---|
| Graph-source arms: PROVE-style LLM pair labels; AgentScaler-style parameter-similarity graph with LLM check | "verified vs derived dependencies" against the closest prior work | secondary; only on the ~6 training envs (PROVE-style over all 519 menus is about 800,000 pair judgments); scope not decided |
| Abstention mix: no-abstention run and high-share run | refusal mixing has hurt elsewhere | planned if budget allows |
| Unrelated-envs-only (the 25 generalization envs) | transfer claim | planned if budget allows |
| APIGen-MT-5k on Qwen3.5-4B | matched public-data baseline (EnvScaler Table 10 does this) | optional; dataset is public (`Salesforce/APIGen-MT-5k`); a search found no existing Qwen3.5-4B model trained on it; license, size and format not yet checked |

Count: 3 core runs minimum; 8 to 9 at full scope. One training run per arm (Grafting and PROVE do the same); a second seed only for the core arms if affordable.

## 5. Evaluation protocol

- BFCL v4 by category and tau2 (airline, retail, telecom), plus untouched Qwen3.5-4B rerun on our harness with the official leaderboard row and its snapshot date next to it (Grafting does this, `grafting-fathoming.md`).
- Five evaluation runs, mean and standard deviation, plus a bootstrap over items. About 45 evaluation passes for 9 models; tau2 passes also need a user simulator.
- Non-regression defined before looking at results (a preset maximum drop or intervals), per `ToolResearchImplementation.md` section 8.4.
- v4 aggregation: take the weights from the installed harness code, not the paper (the paper and leaderboard text conflict, `bfcl.md`).
- Public checkpoints (xLAM-2, LoopTool, Fathom, PROVE) appear as labelled context rows, never as controls.

## 6. Contamination and exposure

- Name check against BFCL multi-turn function docs and the tau2 tools: 13,387 tool definitions, 15 name matches with BFCL (`send_message`, `create_ticket`, `lock_doors`, `echo`, `sort`...), 0 with identical parameter names, 0 with tau2 (43 tools found by a code scan that may be incomplete). Names only; semantic similarity not yet computed.
- Grafting reports the same kind of table against BFCL v4 multi-turn (15 function-name overlaps, 1 strict-schema, 0 of 415 exact prompts, max similarity 0.723) and removes nothing (`grafting-fathoming.md`). EnvScaler's similarity ablation (its Table 5) used embeddings of environment topic and tool descriptions; its measure is not specified in detail (`envscaler.md`).
- Proposed tiers (not decided): exposed (built to mirror a benchmark class, e.g. Medusa for tau2 retail, Duffel, Jira, Smartcar, Mem0/Letta/Redis), related (same product family or similarity above a threshold fixed in advance), unrelated (the 25 generalization envs).
- Existing 13-gram text decontamination covers generated text only, not domain exposure.

## 7. Data estimate (planning numbers, not measured)

Reference sizes: APIGen-MT 5,000; EnvScaler about 9,000; Grafting 12,745 kept; DIVE 12,000 fixed.
- Plan about 10,000 to 12,000 accepted episodes per training set, equal across arms.
- Shared across arms: single-turn, abstention, web search, memory, about 6,000 to 7,000.
- Multi-turn state family regenerated per arm: about 5,000 each; 6 variants (A, B, C, two graph-source arms, optional baseline) about 30,000.
- Total about 36,000 to 37,000 accepted episodes. Abstention and unrelated-only runs reuse existing episodes.
- Not included: acceptance yield (unmeasured; the first smoke run gave 204 rows), cost of the graph-free clusters.
- Token volume: median row 7.6k tokens in the first batch, so about 90 million tokens per 12,000-episode run, long tail capped at 128k.

## 8. Findings from prior work that change the plan

- ToolACE: removing its dependent-call data barely changed BFCL v3 (57.97 vs 58.19, Table 7), while removing irrelevance and missing-parameter data cut irrelevance to 6.99 (`toolace.md`). A null result for dependencies on BFCL is plausible; state in advance where we expect an effect (tau2, create-then-use tools) and report both.
- PROVE: SFT on its data scored below base on tau2 for 3 of 4 models; its BFCL gain was +10.2 on Qwen3-4B but +0.1 to +3.7 on the others; single seed (`prove.md`). We have no RL, so say so up front.
- Refusal mixing: Grafting's no-call augmentation cost 2.0 overall (`grafting-fathoming.md`); LoopTool's relevance fell below its base (61.11 vs 77.78, `looptool.md`).
- Missing-function data: EnvScaler had none and Miss-Func did not improve (`envscaler.md`); Grafting's task modes (normal, miss_func, miss_param, error_recovery, long_context) mirror BFCL categories; we lack error recovery.
- PROVE robustness settings: distractors 40%, enum stripping 30%, irrelevance 5%, information levels 60/20/20 (`prove.md`). Our menu mix is 60/25/15.
- BFCL itself builds multi-turn data from a hand-built dependency graph over 8 API suites, scripted user turns, state plus response checks per turn, all turns must pass, more than 20 steps fails (`bfcl.md`).
- tau2 user-simulator error rates measured at 47% airline, 40% retail, 16% telecom, which caps tau2 numbers (`tau-bench.md`).
- Statistics in the field: Grafting five evaluation runs with std, single training run; others single values. Nobody else handles benchmark overlap beyond Grafting's table.
- LLM-judged checks leak: a blind audit found 22% of judge-passed Firefly tasks still failed a criterion (`firefly.md`); our acceptance stays programmatic.

## 9. Not yet read

Magnet, ToolLLM, StableToolBench, AutoForge, Tool-N1, ToolRL, ReTool, WebSailor-V2, ToolWeave, ToolLoop, xLAM. Also unread: BFCL V1/V2 blogs, the leaderboard table, tau2's retail policy appendix, tau-bench example trajectories. Official Grafting code was only listed, not read.

## 10. Open decisions

1. Graph-source arms in the two-week scope or future work.
2. Exposure tiers in the paper, or only the exposed label.
3. Fourth arm (graph-free menus plus the spine).
4. Where the dependency artifacts are committed (envs repo `deps/`, APIGen-MT `artifacts/v1/`, or Hugging Face).
5. Whether to check the APIGen-MT-5k license and format and keep that baseline.

## 11. Generation (multi-turn state family)

Every episode is generated on its own; nothing is derived from a kept base.

1. **Draw the axes.** Each episode draws a value for each axis before anything is built. The plain value is the most common. Proposed chances (to be set by the pilot, not taken from any benchmark's counts): information withheld 15%, tool unavailable 12%, no call needed 8%, large results 25%, a user-caused failure that the model must recover from 18%, distractors in the menu 40%, enum stripping 30%. Depth comes from its own distribution. About 42% of episodes come out plain. The policy-constraint axis is not in this step: a refusal has no programmatic check, so it waits for the policy dialogue family.
2. **Pick the menu** from the arm's cluster set, at most 40 tools.
3. **Build the base blueprint** for the axes that change the plan: depth, policy constraint, failure and recovery, no-call turn.
4. **Apply the drawn transforms** (withheld value, tool made unavailable, distractors and enum stripping), then discard the base. Each base becomes exactly one episode, so the dataset has no near-copy pairs.
5. **Accept programmatically:** per-turn state checks, any call order that reaches the same state, a step cap for runaway loops. Nothing is copied from a benchmark's items, categories or statistics.

A drawn transform that cannot apply rejects the episode (and is counted); it is never silently kept plain, so the realised mix is the reported mix.

What each arm may use:

| | A | B | C |
|---|---|---|---|
| Tools in menus | all | only tools callable on the seeded world | all |
| Cluster set | graph-aware (v1.4) | graph-free | graph-free |
| Path and spine | skeleton from the d4 graph | tools sampled from the menu, no edges | same as B |
| Setup calls | in the spine | none; the teacher finds them from execution feedback | same as B |
| "Only works after" hints and example setup | yes | no | no |
| Repair rounds | 3 | 3 | 3 |

Depth comes from the skeleton in A and from free planning in B and C, so the depth distribution may differ per arm; it is reported per arm and accepted counts are equalised.

Shared across arms (not part of this step): single-turn, web search, memory and the policy dialogue family.

## 12. Code to build

Axis draw (`v1_axes.py`), arm switch and graph-free clusters, the callable-tool list for B, the one-episode-per-base transform step, per-arm reports, then a pilot on Jira, Duffel, Letta, Medusa (high dependency) and Smartcar, Nextcloud, Zulip (low dependency) on the local Qwen. The step-by-step plan is in the session plan file.
