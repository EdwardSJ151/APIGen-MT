# Decision log (for the paper)

Every design decision taken so far, with the reason, whether prior work backs it, and where it lives. Decisions with no precedent are listed on purpose: the paper must say which parts are new and which are borrowed.

Conventions
- **Source**: who decided (user = the project owner; claude = proposed by the assistant, accepted by the user unless marked "unreviewed").
- **Precedent**: `found` (a paper does it, with the file or link), `none found` (searched or read, nothing), `n/a` (an engineering or scope choice).
- Claims about papers come from `docs/prior-work/*.md` (subagent readings, NOT yet checked against the papers) or from search-result snippets (2026-12-17; the papers were not opened). Check each against the source text before it goes into the paper.
- `configs/v1.json` is authoritative for numbers. `docs/ablation-plan.md` section 11 is out of date (see "Known inconsistencies" at the end).

## A. Principles

| # | Decision | Source | Why | Precedent |
|---|---|---|---|---|
| A1 | The goal is training data that improves BFCL v4 and tau2-bench; we are not benchmaxxing. Scenarios, personas and messages are always invented. Nothing resembles an eval item. Benchmarks are read for structure only. | user | Avoid contamination and the accusation of targeting; the claim has to be that the generation method helps, not that we copied the test. | Grafting reports an overlap table against BFCL v4 and removes nothing (`prior-work/grafting-fathoming.md`). Nobody else handles overlap beyond that. |
| A2 | Do not target each benchmark category independently; generate in ways that help several categories (axes below). | user | Same reason; category-by-category generation is what a benchmaxxing reviewer would object to. | n/a |
| A3 | GRPO and any RL are out of scope; everything is SFT on Qwen3.5-4B. | user | Scope and the two-week deadline. | PROVE's gains are RL-adjacent; we say up front we have no RL (`ablation-plan` section 8). |
| A4 | The method must be reproducible and well scoped. No hand-edited override files for clusters: the cluster build is a method, run the same way for every env. | user | A paper method cannot depend on per-env manual edits. | n/a |
| A5 | Do not over-specify scenarios or force one style (for example "brief replies"). Styles and personas are sampled; behaviors that fit the scenario are kept. | user | Over-specified generation narrows the distribution. | Multi-sample prompting found diversity tuning has task-dependent effects on utility (arXiv 2506.21138, snippet only). |
| A6 | Acceptance stays programmatic (state and fact checks), never an LLM judge. | claude, user kept | LLM-judged checks leak: a blind audit found 22% of judge-passed Firefly tasks still failed a criterion. | found: `prior-work/firefly.md`. |
| A7 | Generation must not depend on API keys. Envs are self-contained. BFCL's own classes log in once with credentials inside the env, so later calls carry no key; constants the model cannot know are hidden and filled at execution. | user | Reproducibility and the real BFCL behavior (checked 2026-12-14 against every installed function doc). | n/a. Details in `v1-methodology.md`, "Credentials in BFCL v4". |

## B. Environments

| # | Decision | Source | Why | Precedent |
|---|---|---|---|---|
| B1 | 62 envs in scope: the BFCL v4 envs, the tau2 envs and 8 generalization envs. The generalization envs exist so we can train and test outside the benchmark domains. | user | Transfer claim needs whole held-out ecosystems. | none found for the held-out-ecosystem design; EnvScaler uses a similarity ablation (`prior-work/envscaler.md`). |
| B2 | Start from the Hugging Face worlds. Every fix we make to a world or recipe persists in the repo or on Hugging Face and is fetched by a setup script (`envs/fetch_generator.py`), so a fresh machine reproduces the start state. Data is downloaded in the job before generation, never on the login node. | user | Reproducibility. | n/a |
| B3 | A tool that fails only because an entity it needs does not exist yet must be callable (through a recipe that creates the entity). Tools gated by the product itself (plan, feature, subscription) are left out for now (1,009 tools). | user | The create-then-use tools are what makes the data stateful. | The dependency-chain idea is shared with APIGen-MT, PROVE, Grafting (`ablation-plan` section 1). |
| B4 | Env defects found while probing are fixed in the env (reading the vendor docs), with a regression snapshot before and after each change. | user | A defect in the env can teach wrong tool calls. | n/a |
| B5 | Known deviations accepted by the user: seeded or assumed data in a few envs (Zammad channels with inert placeholder secrets, bunq persona rows, the Exa history webset, a Zulip deactivated-realm text); Nextcloud recorded server answers replaced by logic written from the vendor source. They are listed here so the paper can disclose them. | user | Keeping the envs usable. | n/a |
| B6 | Transport arguments with no decision in them (bunq session header, User-Agent, Tesla access token and region, Bluesky authorization) are hidden from the menu. | user | A model that copies them learns nothing about choosing tools. | n/a. `v1-methodology.md`, "Hidden transport arguments". |
| B7 | Filler values in recipes ("a", "d2", "probe") are replaced by realistic values proposed by the teacher and kept only when the recipe still replays. The planner also rejects plans that hold a filler in a free-text field. | user | The model should not learn to copy filler. | n/a |

## C. Dependency graphs and clusters

| # | Decision | Source | Why | Precedent |
|---|---|---|---|---|
| C1 | The dependency graph is built by execution: probe edges, replay-verified recipes, d4 skeletons. One graph per env, committed at a fixed place per env (`envs/<env>/deps/`). All 62 graphs were read by hand after the automatic pass. | user | LLM-labelled graphs (PROVE, Firefly) have no execution check. | none found that ablates graphs; others derive them by LLM or parameter similarity (`ablation-plan` section 1). |
| C2 | Clusters ("conglomerates") are built from tool-name and description similarity blended with verified edges, target size 24, small units pooled. Versions v1.1 to v1.4 are in the changelog. | claude, user accepted | Menus must be topical and varied in size. | TDScaling samples semantic "business clusters" of tools (arXiv 2602.03219, snippet only). |
| C3 | A second, graph-free cluster set exists for arms B and C (edges removed, always-on tools chosen by a name rule, weights without chain length). | user | One shared set would leak graph information into the arms that must not have it. | n/a |
| C4 | The always-on tool selection is rule-based and deterministic. | user | Reproducibility. | n/a |

## D. Generation design

| # | Decision | Source | Why | Precedent |
|---|---|---|---|---|
| D1 | Every episode first draws a value for each capability axis (information completeness, tool availability, observation volume, depth, menu composition, disclosure style, and others). Most draws are plain. Axes are justified by what prior generators vary, not by benchmark categories. | user + claude | See A1 and A2. | PROVE (distractors, enum stripping, information levels), ToolACE-MT, Grafting task modes (`ablation-plan` section 8). |
| D2 | The withheld-value axis is the analogue of BFCL's miss-param style: one turn asks for one action that needs a typed value the user does not give (never an id, never something said earlier), and the assistant must ask. The rule is ours. | claude, user kept | Teaches asking instead of guessing. | The category exists in BFCL and Grafting's `miss_param`; the exact rule is ours (none found). |
| D3 | Transforms (withheld value, tool unavailable, distractors) are applied to the validated base and only the transformed episode is kept (one episode per base, no near-copy pairs). A transform that cannot apply rejects the episode and is counted. | user | Pairs of near copies waste training signal; silent fallback would misreport the mix. | none found. |
| D4 | The pilot uses only perturbed episodes, one perturbation each: withheld 35%, tool unavailable 30%, large results 35% (`axes.exclusive` in the config). Plain episodes are left out because the base model already does well on them. The failure, no-call-turn and enum-stripping axes are at 0 in the config. | user | Plain episodes carry less signal; failure and no-call need their own checks. | none found. |
| D5 | The assistant is never taught to make a mistake: the failure axis (when enabled) is user-caused (a wrong or stale value), and the correct next step is a lookup or a question. | claude, user kept | Training on assistant errors would teach errors. | n/a |
| D6 | A per-env quota decides how many episodes to accept, and a scheduler draws one kind per attempt (plain, withheld, tool unavailable, large results; shares 0.25 each). A rejected attempt is replaced by a new attempt; the accepted count is the final count. A kind is dropped after 20 attempts at under 5% yield; attempts are capped at 12 times the target; state is resumable. | user | The number we set is the number we get. | none found. |
| D7 | Plan calls have a 32k-token cap, rollouts 32k, a sample cap of 128k tokens. Rows over 24k tokens are kept. Caps are never set low "for speed". | user | Low caps cut reasoning and truncate rows. | n/a |
| D8 | Final counts per arm: 2,287 multi-turn episodes. Shared across arms (single-turn 1,488, abstention 744, memory 900, web search 500): 3,632. The whole job is 10,493 episodes. Halved from the first plan, and memory and web search reduced, to fit the deadline. | user | Deadline. | Reference sizes: APIGen-MT 5,000, EnvScaler about 9,000, Grafting 12,745 (`ablation-plan` section 7). |
| D9 | The teacher on the cluster is DeepSeek V4.1 Flash with high thinking; locally it is Qwen4-35B-A3B for prototyping. The student is Qwen3.5-4B. The 4B model is also used for a perplexity check on the generated data. | user | Hardware and cost. | n/a |
| D10 | Every BFCL category has data: multi-turn state, single-turn (simple, multiple, parallel, parallel-multiple), abstention (irrelevance, underspecified, relevance), memory (three backends), web search. Nothing is copied from the benchmark. | user | Cover the categories the benchmark scores, from our own envs. | BFCL structure from `prior-work/bfcl.md`. |
| D11 | Non-repetition (decided 2026-12-17): see section G. | user + claude | | |
| D12 | The final-state comparison ignores the sentence punctuation and spaces at the end of free-text values (strings with a space in them); a single word (a name, an id, a code) is compared as it is. Timestamps were already compared as instants. Found on Letta arm A: 3 of the 10 "object differs" rollout rejections that were read in full were a trailing period the user's sentence put after a description, or an optional field the teacher added (that stays a rejection). Episodes accepted before this change were hashed the old way. | user approved, claude implemented (2026-12-17) | A period after a value is not another state, and the accepted episode still holds what the teacher actually did. BFCL-style checks (which tool, which ids, which values) are unchanged. | n/a (BFCL compares state exactly; that strictness applies to the model under test, not to our acceptance of teacher data). |
| D13 | A read-only SQLite store gets one connection per thread (`envs/service_env.py::open_store`, 46 envs). Found on the first cluster run: the web corpus kept one connection per process and 16 worker threads shared it (Tavily, Exa, Firecrawl, Column errors `InterfaceError`, `NoneType` rows; Firecrawl aborted with heap corruption). Reproduced: 70 errors in 600 Tavily calls and 105 in 320 Exa calls at 16 threads, 0 at one thread or with a connection per thread; a shared connection under 16 threads gave 1,715 errors in 4,800 plain queries. | claude, checked | no precedent searched: a library-level rule (sqlite connections are not safe to share across threads when each thread reads) | |
| D14 | Required parameters are restored in the nine envs whose builders wrote `required: []` (Column, Redis, Bluesky, Alpaca broker, Firecrawl, Tesla, Shippo, 1NCE, Mobilerun), from each env's own `spec/ops.json` (Redis: the commands' optional flags). The builders said the service reports missing members itself; the runtime still does (every restored parameter is `x-service-validated`, 0 runtime-checked), so env behaviour is unchanged. Redis's 75 either/or and block arguments stay out of the list and say "Required." in their description, like Bluesky's. Why: the tool schemas shown to the model carried no required list, so withheld-value tasks could never be built (0% in those envs) and the training data taught that nothing is required; a BFCL function doc always lists them. The probe's fallback had marked every parameter required, which also gave the graphs false needs (70 Column tools lost one). | user decision after claude's finding | BFCL function docs carry `required`; the multi-turn missing-parameter category depends on it | |
| D15 | An episode whose tool results contain `internal_error` (a Python exception of the env, not an answer of the product) is rejected at scoring. A modeled transient error (Bluesky's 502) is kept. | claude | | |
| D16 | A rollout stops with `context_cap` once the conversation holds more than 384,000 characters (128k tokens at about 3 characters per token); plan-stage size checks use the reference run and a rollout can fetch more (4 rollouts sent 417k tokens to a 262k-token teacher; 11 accepted episodes were over 128k by estimate). | user (128k cap), claude | | |
| D17 | `load_env` raises the env's own error when a world cannot be built, and answers None only for a world other than `normal` that the env does not have. It used to answer None for any failure, so a Mem0 env without its interpreter showed only `NoneType has no attribute tool_specs` (282 attempts). | claude | | |
| D18 | Rejection records keep up to 12,000 characters of the last plan (700 before), so a rejected plan can be read. | claude | | |
| D19 | The Mem0 env runs in its own Python 3.12 venv, built by `sauron/gen_setup.sh` with `uv venv --python 3.12` (uv fetches CPython from github.com, which `setup_eval.sh` already needs): its embedded PostgreSQL (`pgserver==0.1.4`) has a wheel for 3.12 only and the job image has 3.14. Tested in a clean `python:3.14-slim` container as root: setup runs, the embedding model is fetched, 20 of 20 probed Mem0 calls succeed. | claude, tested | | |
| D20 | `envs/datasets.json` gains `needs`: the data an env reads from other envs' folders (`a033_appium_android` needs `e031_apps_store_bundle` and `n111_phone_specs`, `n045_currency_exchange` needs `e018_news_calendar_economic` and `n161_market_screener`, `twelve_data_markets` needs `n161_market_screener`; about 0.37 GB), and `fetch_generator` downloads them. Found on the cluster: `n045_currency_exchange` accepted 0 of 15 in every arm because `market.sqlite` of `n161_market_screener`, an env outside the 62, was never downloaded (260 of its 265 rejections were `MissingData`). Found the rest by tracing every file (including sqlite connections) that each of the 62 envs opens while it loads and runs its probe calls: no other env reads a folder the job does not fetch. | claude, checked | | |

## E. Experiment arms

| # | Decision | Source | Why | Precedent |
|---|---|---|---|---|
| E1 | Three core arms. A: all tools, graph-aware clusters, skeleton spine, "only works after" hints and example setup. B: only tools callable on the seeded world, graph-free clusters, no graph information. C: all tools, graph-free clusters, no graph information, execution feedback only. | user | A against B isolates the overall effect, B against C the tool coverage, C against A the graph bundle. | none found: no read paper ablates dependency graphs (`ablation-plan` section 1). |
| E2 | Equalized across arms: menu cap and size distribution, accepted count per env, personas, teacher, seeds, repair rounds (3). Depth is reported per arm because it comes from the skeleton in A and from free planning in B and C. | claude | Fair comparison. | n/a |
| E3 | Manipulation check: the share of accepted episodes that call a dependent tool, per arm. | claude | Arm C may collapse into arm B if the teacher cannot use dependents without a spine. | n/a |
| E4 | Secondary runs (not yet scheduled): graph-source arms (PROVE-style, AgentScaler-style) on the training envs only; abstention mix; unrelated-envs-only; an APIGen-MT-5k baseline; a pilot-envs-only training run. | user | Support the main claims; budget decides. | PROVE and AgentScaler are the closest prior graph sources. |
| E5 | Existing public checkpoints appear only as labeled context rows, never as controls. | claude | Different data and recipes. | n/a |

## F. Evaluation

| # | Decision | Source | Why | Precedent |
|---|---|---|---|---|
| F1 | Official BFCL v4 and tau2 harnesses. Allowed substitutions: web search through a local SearXNG instead of SerpAPI, and a different user simulator. Not allowed: coverage, temperature, mode and the memory setup must match the official run. tau2 is left ready but disabled until a judge model is available. | user | Reproducibility without paid keys; the substitutions do not change what is measured. | n/a |
| F2 | Five evaluation runs with mean and standard deviation, a bootstrap over items, and a non-regression rule fixed before looking at results. v4 aggregation weights are taken from the installed harness code. | claude | The paper and leaderboard text conflict (`prior-work/bfcl.md`). | Grafting uses five evaluation runs with standard deviation. |
| F3 | Domain exposure: envs built to mirror a benchmark domain are labeled "exposed" (for example Medusa, Duffel, Jira, Smartcar, Mem0, Letta, Redis); the transfer claim uses the unrelated envs. A name check found 15 tool-name matches with BFCL and 0 with tau2. Text decontamination uses 13-grams. Tiers beyond the label are undecided. | claude, user asked for dedup and a naming analysis | Domain exposure is not covered by text decontamination. | partial: Grafting's table, EnvScaler's embedding similarity (`ablation-plan` section 6). |

## G. Non-repetition (decided 2026-12-17)

Problem. The first design gave the planner the last 10 goals of accepted episodes in the cluster, and only for multi-turn episodes. The other families had only an exact-hash check. A rejected goal could be proposed again, and old goals dropped out of the list.

Decision (user approved the plan, then asked for this log before implementation):

1. One ledger per scope, kept on disk, recording every attempt that passed planning, rejected ones included. A rejected slot is retired and never planned again. Scopes: cluster (multi-turn), cluster plus kind (single-turn, abstention), backend (memory), corpus (web search).
2. The planner sees the whole list of goals in its scope, not a window. Counting tool and edge use per scope replaces a model-written summary sentence.
3. Coverage steering in code: spine and path sampling favor the least-used tools and dependency edges of the cluster. For single-turn and abstention, call sets already used are skipped; for web search, used chains and start pages are skipped; memory receives the topics and anchors already used.
4. Attempts run in fixed rounds. Every attempt in a round sees the ledger as it was at the round's start and gets a different least-used target. The ledger merges in index order at the end of the round, so a run is reproducible whatever the worker timing.
5. A plan whose goal is too close to a ledger goal is dropped before the expensive rollout. The threshold is set on real accepted episodes first.

| Part | Precedent |
|---|---|
| Showing the generator what it already made | found: Iceberg (arXiv 2507.09948) and MetaSynth (arXiv 2504.12563); Dynamic Context Evolution (arXiv 2604.07147) argues that standard fixes give the model no memory of what it produced and reports 34% near-duplicates by batch 200 in one domain (4% in another). |
| Dedup against everything kept so far, not per batch | found: NVIDIA's financial-headline pipeline (65% of a naive 50,000-headline run removed as near-duplicates). |
| Similarity filter before use | found: Self-Instruct (ROUGE-L against the pool; 0.7 reported by a blog, check the paper); DataGen (similarity matrix). |
| Coverage-weighted sampling over tool clusters and graphs | found in part: TDScaling (arXiv 2602.03219), BehaviorPilot (arXiv 2611.39666), EnvFactory (arXiv 2605.18703), ToolMind (arXiv 2511.15718). None reports a least-used-first rule. |
| Least-used-first sampling of tools and edges | none found. |
| Retiring rejected goals | none found. |
| Fixed rounds with a frozen ledger merged in index order | none found (closest: NVIDIA's iterative refresh). |
| Skipping used call sets (single-turn, abstention) and used chains (web search) | none found. |

Implementation (2026-12-17, `src/v1_ledger.py`; settings in `configs/v1.json` under `generation.novelty`):
- The ledger is `ledger.jsonl` in the output folder. A scope's view is frozen when an attempt starts; `merge` runs at the end of each round and orders the round's notes by attempt number.
- A round has at most `round_per_worker` (2) times the workers in attempts and never more than the accepted episodes still missing, so the target is not overshot. The price is that workers wait for the slowest attempt of a round; throughput should be compared with the old loop.
- Goal similarity is the word overlap of the goal sentences, limit 0.5 (provisional). On the 71 accepted episodes of the local run (70 pairs within a cluster) the highest overlap was 0.30, and none of those pairs was the same task, so no threshold could be calibrated; 0.5 would have dropped nothing. Re-measure once a few hundred episodes exist.
- Memory and web search are checked in code only: a memory sheet that shares 3 or more anchors with earlier sheets of the backend is dropped before the narration calls, and a web chain never starts at a page that started an earlier chain. The sheet prompt does not list earlier anchors (about 2,400 words by the end of a backend), so the model can still reinvent them and the check rejects it.
- Single-turn and abstention scopes are cluster plus kind, so a scope only sees its own kind. The first tool of a draw is the one at the attempt's rank in the least-used order; the remaining tools and arguments are still random, and a draw whose exact calls were used before is dropped.
- A count-mode run (`--count`, used for smoke tests) has one ledger view for the whole run and merges at the end, so it gets slot spreading but no avoidance between attempts.
- The local 30-per-arm run (2026-12-17) switched code in the middle: Letta A ran on the old window of 10 goals, Letta B and C on the ledger. Compare Letta across arms with that in mind.

Risk to report: diversity is not utility (arXiv 2506.21138), so the similarity threshold and the coverage rule are checked against what the model gains, not only against the duplicate count.

## H. Provisional findings (local Qwen4 teacher, 2026-12-17; do not quote as results)

- 63 accepted episodes from Jira and Zulip (30 in each arm target, 10 per env and arm). Yield: Jira A 42%, B 59%, C 52%; Zulip A 22%, B 59%, C 38%. Arm A loses most at planning (25 plan rejections on Zulip A against 3 on B).
- The withheld axis was the bottleneck: Zulip 1 of 21, Jira 7 of 22. Causes: the planner put the typed-value call in a multi-call turn, or the value was optional. The error message now names the blocking calls.
- Four crashes (`TypeError: '<' not supported between int and str`), all in arm A with the withheld axis; not yet located.
- Rollout rejections (25) are mostly teacher behavior: lookups before acting, near-twin read tools, lookups of objects the plan creates.
- Earlier smoke and pilot results are in `v1-review-round1.md`.

## I. Open decisions

1. Graph-source arms in the two-week scope or future work.
2. Exposure tiers in the paper, or only the label.
3. A fourth arm (graph-free menus plus the spine).
4. Whether the APIGen-MT-5k baseline stays (license and format unchecked).
5. Near-twin read tools in the rollout check: relax it or keep it strict.

## Known inconsistencies

- `docs/ablation-plan.md` section 11 lists chances for failure (18%), no-call (8%) and enum stripping (30%); `configs/v1.json` has them at 0 and runs the pilot with three exclusive axes. The status line in that file ("nothing is implemented") is also out of date.
- The prior-work notes are unverified readings; every number taken from them must be checked.
