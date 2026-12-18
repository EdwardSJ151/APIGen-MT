# Cluster run 1: what the data shows

Snapshot of the first DeepSeek generation job (code at commit `87bb627`: no ledger, no punctuation fix, no mixed-id fix). Bundle taken about 8 hours into the job. 19 of 62 envs had started; 53 arm runs, 49 finished.

Counted by program over all records unless it says "read". Read: about 20 accepted episodes in full and the final turns of about 10 more, across 14 envs. About 2,350 accepted and 4,440 rejected episodes exist, so most were not read.

## Totals

- 2,348 accepted. Finished runs: 2,264 accepted of 6,577 attempts (34%).
- 4,441 rejections: 1,834 at rollout, the rest at construct or transform.
- Accepted shape: 4.3 turns and 6.7 calls on average (median 4 and 6). 11% of turns make no call. 46% of turns make two or more calls. Same in all three arms.
- Yield, arm A against B: lower in 14 of 15 envs that have both complete (Jira is the exception).

## Quality of the accepted data (read)

Where it exists, it reads as good multi-turn tool-use data: natural user turns that give every value, calls that carry ids across turns, parallel calls, honest final replies. Tool-unavailable episodes refuse first and call the tool after the restore notice. Withheld-value episodes ask for exactly the one missing required value, get it, then call.

## Defects, each checked

### Reproduced locally

1. **Thread-unsafe shared sqlite connection** (`envs/service_env.py::open_store`, cached per process, used by every worker thread). Tested all 18 envs that ran by running their probe calls from 1 and from 8 threads, each thread with its own env instance. Errors (Python-style): Tavily 0 → 2, Exa 0 → 34, Firecrawl 0 → 9, Column 0 → 2; the other 14 envs 0 → 0. At 16 threads Tavily had 70 errors in 600 calls and Exa 105 in 320. Using one connection per thread (a scratch wrapper, not committed) gives 0 errors in all four. The cluster ran 16 workers.
   - Same error signatures as the cluster logs: `InterfaceError: bad parameter or other API misuse`, `TypeError ... 'NoneType'`.
   - 46 envs call `open_store`, so a fix inside `open_store` covers all of them. Two callers use `create_function` (e052, n161), which a wrapper has to replay on each thread's connection. Five set `row_factory`.
   - The repo's own tests for 35 of those envs: identical results with and without the per-thread store (32 pass, 1 fails identically). The Column release test was too slow to run (13+ minutes) and was left out.
2. **Withheld never works in Redis, Column, Bluesky, Alpaca broker, Firecrawl.** `required_params` returns an empty set for every tool in these envs (0 of 489, 265, 240, 156, 51 tools), because their `spec/domain.json` declares `required: []` for every tool. The tools shown to the model in their episodes carry no required list at all (Redis 0 of 39 shown, Column 0 of 8, Bluesky 0 of 27; Letta 12 of 22, Jira 22 of 29). So the validator can never find a withheld candidate, and the training data teaches that no parameter is required. Reproduced with a forced Redis run (5 of 5 rejected): two of the rejected plans have valid candidates under the real function once the probe's required lists are used instead.
   - Thirteen of the 62 envs have 0 or very few tools with a required list. Eight of them still hold the information in their own `spec/ops.json` (Column, Firecrawl, Bluesky, Alpaca broker, Tesla fleet, Shippo, 1NCE, Mobilerun). Redis keeps it as `optional` flags on command arguments in `ops.json`. fec_campaign_finance, n062_viator_tours, n128_company_registry and l013_scholarly have no required flag anywhere in their spec, so they may be genuinely all-optional.
   - The probe's `required` is not a substitute: for these envs it lists nearly every parameter (Column `cards_create_card`: 13 of 13), so `miss_param_tools` is meaningless there. Checked for Column only: rebuilding from `ops.json` gives `authorized_user_entity_id, card_account_id, type` for card creation, which matches the real API.
3. **Mem0 (282 attempts, all `NoneType has no attribute tool_specs`).** `load_env` swallows the fixture error. The engine raises a clear error (`engine.py:37`) when no interpreter has `mem0ai`; the cluster has no `.venv-mem0`. The venv's Python must be 3.12: `pgserver==0.1.4` (embedded PostgreSQL) has a wheel for 3.12 only, and the cluster job builds on 3.14. Other pins have 3.14 wheels (checked: onnxruntime, numpy, psycopg-binary, bcrypt, tokenizers, mem0ai). I did not reproduce the exact swallowed error on the cluster (it can't be seen), only the code path.
4. **Mixed int and str ids crash `instantiate`.** 189 rejections in Zulip, Zammad and Jira. Fixed in `ffceb22`, with a test that fails on the old line.

### Read from the data

5. **Env tool bugs that leak into accepted episodes** (real exceptions, distinct from the thread race): Jira `create_statuses`, `remove_field_association_scheme_item_parameters`, `remove_fields_associated_with_schemes` (x2); Column `transfer_ach_create_transfer` (x7, `TypeError: expected string or bytes-like object, got 'int'` while the schema allows a number); Zammad `create_calendar`; Medusa `post_carts_id_customer`. About 14 calls in all. Not bugs: Bluesky's 502 (`transient_error`, rule BS-01, deliberate) and Zammad's `TypeError` text inside an `ok: true` result (a recorded Ruby response). A filter should key on `error.type == "internal_error"`, not on exception names.
6. **Env behaviours seen in accepted episodes:** Letta `update_user` echoes new values but does not persist them; Mastodon ignores the mute duration; Firecrawl batch scrape completes with 0 pages.
7. **Context overflow:** 4 rollouts sent 417k tokens to a 262k-token teacher. Plan-stage size checks use the reference run's results, but a rollout can fetch more. By a rough characters-per-token estimate 11 accepted episodes exceed 128k tokens.
8. **Rejection records cut the plan at 700 characters**, so 430 of the 433 withheld rejections could not be diagnosed from the cluster data.

### Checked and dropped (do not act on these)

- **Relaxing the state check for value type or case.** Only 3 rollout rejections differ purely in scalar form (`7011` against `"7011"`) and 22 in case or punctuation: about 1.4% of rollout rejections. BFCL's multi-turn checker compares instance state exactly (`state_checker` / `_compare_instances`); case folding exists only in its single-turn AST check. Not worth the risk.
- **Ignoring Tavily's `logs` table and extra search calls.** Would flip 55 of 345 Tavily rollout rejections (16%) at most.
- **Capping large_results to clusters that have a big tool.** Most accepted large-results episodes come from clusters with none (Medusa 49 of 49, Column 66 of 72, Redis 49 of 64), because several calls add up to 8,000 characters. The cap would have removed most successes.
- **Disabling withheld in Column, Redis, Alpaca broker, Bluesky for lack of capability.** They have plenty of tools with a required free-text parameter once required lists are right. Only Smartcar (no such tool; 1 of 102) lacks the capability.
- **Redis large results (10%):** a forced local run (5 attempts, 1 accepted) failed for four different reasons, so no single cause. Re-measure after the required-list fix.

## What the rollout rejections are

Of 1,834, by first failing turn: 32% same tools and counts with different argument values, 26% extra write calls, 18% an expected call never made, 14% extra and missing, 9% extra reads only. Within the first group, 43% are the teacher adding optional arguments the user never gave (a legitimate rejection). These are mostly real differences in what the teacher did.

## Fixes made after this analysis, and how each was checked

Nothing is committed. Each fix has a test that fails without it.

| Fix | Where | Check |
|---|---|---|
| One sqlite connection per thread | env repo `envs/service_env.py::open_store` | new test (16 threads, no errors); a shared connection gives 1,715 errors in 4,800 queries; 18-env concurrency test: Tavily, Exa, Firecrawl, Column 2, 34, 9, 2 errors at 8 threads before, 0 after; 35 store-using env test files give identical results (32 pass, 1 fails as it did before) |
| Required lists restored | the nine env builders and their `spec/domain.json` | regenerated files differ only in `required`; no restored parameter is checked by the runtime itself (Redis's 75 either/or arguments are left out of the list and say "Required."); each env's own tests pass (Shippo 75, Alpaca broker 96, Tesla 127, Redis 27, Mobilerun 51, Firecrawl 103, Bluesky 23, Column world seed 6); every recipe replays after `rebase` (0 failures in all nine) |
| Probes, menus and graphs of those nine rebuilt, `envs/<env>/deps/` republished | generator `v1_artifacts.py rebase` (now also refreshes `required`) and the new `publish` | graph depths unchanged; false needs removed (Column: 70 tools lost a bogus `Idempotency-Key` need, Redis 8); `publish` reproduces three untouched envs' committed `deps/` byte for byte; `fetch_generator --check` passes for 62 envs |
| Jira `create_statuses`, `remove_fields_associated_with_schemes`, `remove_field_association_scheme_item_parameters` answer 400 for a wrongly shaped body | `envs/a023_jira` | each reproduced with the recorded arguments; one test |
| Column `transfer_ach_create_transfer` with numeric account and routing numbers | `envs/a026_column/parties.py` | reproduced by replaying the recorded episode; one test |
| Zammad `create_calendar` with day entries that are not objects | `envs/a019_zammad/admin.py` | reproduced; one test |
| Medusa `post_carts_id_customer` wrapped its answer twice, and a projection of a missing relation crashed | `envs/a018_medusa` | reproduced by replaying the recorded episode; one test |
| `load_env` raises the env's real error | generator `v1_envs.py` | test with a broken fixture |
| An episode with an `internal_error` tool result is rejected; a rollout stops at 384,000 characters; the restore turn must use a restored tool; rejection records keep 12,000 characters of the plan | generator `v1_acceptance.py`, `v1_construct.py`, `configs/v1.json` | three tests; of 642 restore turns in the cluster data 4 (0.6%) had no call |
| Mem0 on Sauron: Python 3.12 venv through `uv` | `sauron/gen_setup.sh` | run in a clean `python:3.14-slim` container as root: setup completes, `load_env` works, 20 of 20 probed Mem0 calls succeed |
| 1NCE's recipe held a PEM-shaped placeholder that the env's own secrets test flags (failed before my changes too) | `configs/v1_recipes.json` and the generated copies | the test passes; 123 recipes replay |

End to end with the local teacher: the forced-withheld Redis run that had 0 of 5 accepted gives 2 of 6, and one accepted episode shows the missing-parameter pattern (the user says "Discard the fieldset.", the assistant asks for its name, the user answers, the call follows).

## Not done

- Reading the remaining accepted episodes and the rejections.
- Whether arm A calls more dependent tools than arm C.
- Firecrawl's `realloc(): invalid next size` abort is consistent with the thread race (Firecrawl also errors at 8 threads) but its cause is not confirmed.
- The shared families had not started.
