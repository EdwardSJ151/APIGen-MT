# v1 review, round 1 (first batch: `runs/v1/smoke1`)

Teacher: local Qwen (qwen4-35b-a3b, 3 slots). Student for perplexity: Qwen3.5-4B (GPU 1). 12 envs. Method v1.2.
Numbers below are from this batch (91 accepted episodes, 204 per-turn SFT rows after decontamination); they are a quality probe, not a dataset.

## Gates

| gate | result |
|---|---|
| G1 reachability >= 70% of eligible tools per env | **not met on 7 of 12 envs**: Jira 64%, Nextcloud 66%, Medusa 67%, Alpaca 59%, Duffel 59%, Redis 58%, Column 39% (Smartcar 94%, Mem0 100%, Tavily 77%, Zulip 76%, Letta 75%). The main cause everywhere is "needs an entity the probe could not create" (chains deeper than the rule-based fixpoint); Duffel adds 26 tools the product gates behind a paid plan. `v1_probe_repair.py` (teacher proposes setup and arguments, verified by execution) is the planned remedy and has not run to completion yet. |
| G2 conglomerates coherent, >= 85% write coverage, deterministic | write coverage 87 to 100% on every env; two full runs are byte identical. Coherence read by hand: Letta, Zulip, Smartcar and Jira's issue, workflow, screen and role menus are topical; Nextcloud (controller-level tags) and parts of Medusa (a stock-location delete inside the customer menu) are grab bags. Recorded as a known limit. |

## What the samples look like (read, not only counted)

- **Single-turn**: valid, concise, real ids and values. Perplexity under the student is 1.00 to 1.05: the tool-call tokens are copied from the user's message and the student already predicts them, so these rows carry retention value and almost no new signal. `parallel_multiple` yield was 18% because the teacher issued one call and waited; a "make independent calls together" instruction was added for single-turn requests.
- **Abstention**: irrelevance 11 of 11 (clear refusals, including the harder case where the request fits the product but not the menu); relevance 7 of 11; underspecified was 1 of 11 because only non-id values could be withheld (widened). Perplexity 4 to 6: the refusal and clarification wording is where the student differs most from the teacher.
- **Multi-turn**: natural, dependent calls and brief grounded replies (Medusa, Zulip, Redis, Letta read well). Shape: 3.3 turns and 3.5 calls on base episodes against BFCL's 3.7 and 5.7; turns are one call each whereas BFCL turns often chain two or three. Planner guidance (chained turns, implicit back-references) and the depth target were changed for round 2.
- **miss_func / miss_param / answer_from_context**: yields 67%, 46%, 83%. The Redis miss_param ("Which setting, and what value?") is exactly the intended behaviour. A Letta miss_param withheld a value that earlier answers already contained; withholding now excludes values the conversation holds.
- **Long context**: 10 of 12 candidates were skipped because their results stayed small; round 2 has a dedicated mode on the larger world that starts from tools with big answers.
- **Combos**: 8 accepted, all coupled across products, but the coupling was contrived when the products were unrelated (searching Jira for a flight's booking reference). The planner now asks for one story across both products, and the pair list moves to linked pairs (booking and message, vehicle fault and ticket, trade and message).
- **Web search**: 8 of 10 accepted, but the acceptance only needed the answer string in some result and the model could answer partly from memory; it now needs the answer page itself retrieved, two or more lookups, and a system note to look things up. Question writing is checked against giving the answer away.
- **Memory**: the best episode (Mem0, 12 turns over six conversations) stores facts, updates and deletes outdated entries on corrections, and recalls by search in new conversations. Yield was low (2 of 9). Causes found and fixed: accents ("Gdańsk" vs "Gdansk") and dates as anchors, Letta's block tools not being recognised as memory (the system note now names the tools), Redis keys not rediscoverable in a new conversation (key convention plus `keys`), and raw tool-call text from the server (now rejected, never exported).
- **Drifting envs**: Column's simulated clock creates rows in proportion to the number of calls, so a correct run with one extra read looked wrong. Checkpoints for drifting envs now compare the kinds of rows the writes added or removed, ignoring the kinds that appear on their own (recorded by the probe).

## Perplexity (student, assistant tokens only)

| group | ppl |
|---|---|
| single_turn (all kinds) | 1.00 to 1.05 |
| abstention/relevance | 1.07 |
| memory/vector | 1.43 |
| mt_state long_context, base, answer_from_context, miss_func, miss_param | 1.44, 1.60, 1.78, 1.99, 2.09 |
| web_search | 2.67 |
| abstention/irrelevance, underspecified | 4.38, 6.10 |

38 of 204 rows exceeded 24k tokens and were not scored. A 35-tool menu costs about 10k template tokens by itself.

## Decontamination

17,801 benchmark strings (all BFCL v4 question files, memory prerequisites, tau2 tasks). One episode removed (a short generic memory question close to a benchmark one), no near duplicates once variants of one base are not compared with each other.

## Open items

1. Run the probe repair (needs an idle teacher) and re-check G1.
2. Round 2 (`runs/v1/smoke2`, scale 2) tests the changes above; then the combo pairs with linked stories.
3. Policy dialogue (tau2 style) is not built.
4. Decide whether the SFT rows keep the teacher's reasoning (stored in the raw episodes either way) and whether long-context rows beyond 24k tokens are kept.
