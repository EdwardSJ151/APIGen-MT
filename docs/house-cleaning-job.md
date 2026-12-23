# House-cleaning generation job (planned 2026-12-22)

One Sauron job, 48 h limit, its own output folder (`outputs/gen_house/`), resumable. Stages run in this order; each stage is skipped
when its `done` file exists.

0. **Normal quota first on envs that have no episodes yet** (bunq: 421 tools, 195 writes): 33 accepted per arm, the fast run's quota, so bunq gets
   the same ordinary generation as every other env before any coverage work.
1. **Tool coverage to 60% per env.** Starting point: the tools already called in the cleaned data (`configs/house_used.json`, built by
   `scripts/coverage_used.py` from `runs/v1/clean`) plus stage 0's episodes (`outputs/gen_house/used.json`). For each env under 60% of its probe tools, multi-turn episodes are generated until the
   env reaches 60% or its budget runs out:
   - an episode is accepted only if it passes every usual check **and** calls (with a successful result) at least one tool not called before
     in that env; coverage is updated at the moment of acceptance;
   - each attempt picks a cluster that still holds unused tools, weighted by how many unused tools it holds and inversely by how many
     accepted episodes the cluster already has, so thin clusters come first; one or two unused tools of that cluster are the attempt's focus:
     they go on the menu and into the plan prompt ("the task must call ...");
   - attempts rotate over the arms A, C, B; arm B only targets unused tools it may use (callable on the seeded world);
   - a tool that fails `unreachable_after` focused attempts is set aside and reported, so an env cannot loop on it.
2. **Mem0 on its real extraction.** The env already runs Mem0's own LLM step when `ENV_LLM_BASE_URL` is set; the job points it at the DeepSeek
   server. Every extraction is recorded (`ENV_LLM_CACHE`, keyed by the request) so replays give the same memories and the records ship with
   the data. All Mem0 episodes are generated again (multi-turn and memory). Mem0 is used for SFT only, not in local GRPO.
3. **Memory family modelled on BFCL v4** (scenario sessions): customer, student, healthcare (third person), finance and note-taker roles;
   several long, detail-dense user messages; later recall questions about buried details (counts, relative days, indirect references, a
   required answer format). On the three memory envs.
4. **Hard web search modelled on BFCL v4**: chains of at least 3 hops, longer ones drawn with falling odds (no fixed shares); a generic lead
   sentence then one nested question; no page labels; the answer with its other spellings; about half the episodes see search results
   without snippets (titles and links only); half the system prompts ask for BFCL's `{'answer': ..., 'context': ...}` final format.
   Rejected when the teacher answers without tools, when the episode needs fewer calls than hops, or when the question names a later page.
5. **Arms equalized last**: after stages 1-4, each env's arms are topped up to its largest arm (normal generation, same checks). bunq is
   generated in full (all arms); Appium arm C gets `create_session` on its menus (graph-free name rule, below).

Generator changes (no env change except the Mem0 extraction record):
- arms B/C (no graph information): when a path tool needs an id of one kind (`sessionId` -> `session`) and a tool named `create_<kind>` exists,
  that tool joins the menu (not the path: the model still has to see it is needed). A rule on names only; it is what Appium arm C lacked.
- `focus` tools in `construct_mt`; the `--coverage` driver (`v1_coverage.py`); the memory `scenario` kind; the web-search changes above.

After the job: the same cleaning (scripted checks, every hit read, env-bug cuts), the coverage table, arm counts, GRPO pool and SFT rows.

Job files (env repo): `sauron/generation_house.yaml` (submit this), `sauron/house_stages.sh` (the stages), `sauron/house_plan.py` (work lists),
`sauron/house_summary.py`; `generation_run.sh` hands over to the stages when `PLAN=house`. Sizes (doubled by the user, 2026-12-22): memory scenario 300 per backend, Mem0 plain
memory 104 (a replacement of its old episodes), web search 800; coverage and equalization have no fixed size.

Env fix found by the local test (2026-12-22): bunq `create_company_for_user` stored `{"UserCompany": null}` and dropped every member of the body,
because the read schema (`CompanyRead`) only wraps one object. The generic create and update now fill and update the wrapped object
(`envs/bunq_banking/generic_ops.py`, test `test_a_company_created_for_a_user_keeps_its_details`; all 36 bunq tests pass). No cleaned episode is
affected (bunq had none); the house job generates bunq with the fix.
