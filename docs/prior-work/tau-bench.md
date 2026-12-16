# tau-bench and tau2-bench

Form: FORM.md, applied once per paper (Part A tau-bench, Part B tau2-bench). Sections 3-8 describe benchmark construction and scoring (neither paper trains a model). Section 14 is the extra "Scoring rules and known weaknesses" section. `not found` = searched for and absent from the text read; `unverified` = could not check.

---

# Part A. tau-bench

## A1. Source

- "tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains", Shunyu Yao, Noah Shinn, Pedram Razavi, Karthik Narasimhan (Sierra). arXiv:2406.12045v1, 17 Jun 2024 (the only arXiv version; header says "Preprint. Under review."). The tau2 reference list cites it as ICLR 2025 ("The Thirteenth International Conference on Learning Representations (ICLR), 2025"); I did not read an ICLR camera-ready.
- URL read: https://arxiv.org/pdf/2406.12045 (2,977 lines of extracted text). Code/data: https://github.com/sierra-research/tau-bench (not opened).
- Read in full: main text (pp. 1-9), checklist, Appendix A, B (B.1 API/policy design incl. full retail and airline policies, B.2 data-generation code), C.1 and D.1 data examples. The long example trajectories in C.2 (retail tasks 0, 7, 42) and D.2 (airline task 0) were read only at the opening and by heading, not line by line.

## A2. Goal and claims

- Abstract: "a benchmark emulating dynamic conversations between a user (simulated by language models) and a language agent provided with domain-specific API tools and policy guidelines. We employ an efficient and faithful evaluation process that compares the database state at the end of a conversation with the annotated goal state. We also propose a new metric (pass^k) to evaluate the reliability of agent behavior over multiple trials." "even state-of-the-art function calling agents (like gpt-4o) succeed on < 50% of the tasks, and are quite inconsistent (pass^8 < 25% in retail)".
- Desiderata (Sec 1): agents must "(1) interact seamlessly with both humans and programmatic APIs over long horizons ..., (2) accurately adhere to complex policies and rules ..., and (3) maintain consistency and reliability at scale".

## A3. Construction pipeline

Sec 4 "three-stage approach with a mix of LM and code runs, and human labeling and checking":
- Stage I: manual design of database schema, APIs, policies, "simplest possible database schemas, APIs, and policies with inspiration (and simplification) from their real-world counterparts".
- Stage II: "we create an example entry and use gpt-4 to generate a systematic code snippet to sample scalable entries, and manually polish minor bugs in the code" (App B.2: code uses `random`/numpy; names, streets, cities are LM-generated lists; "we can sample 10,000 users if needed").
- Stage III: manual task annotation and validation with agent runs: "The key challenge is to ensure the user instruction leads to a unique database outcome ... we write an initial user instruction, run a trial with gpt-4-turbo function calling agent, polish the user instruction by examining the trajectory, and do this iteratively until we are certain no ambiguities exist (see Figure 7 in A, where we run each tau-retail task with > 40 gpt-4-turbo trials and check all tasks with zero or low success rates). We can copy and edit agent actions and outputs for ground truth annotation".
- Counts of tasks kept/rejected per filter: `not found` (only final task counts).

## A4. Tools and environments

Table 1: tau-retail "500 users, 50 products, 1,000 orders"; "7 write, 8 non-write" tools; 115 tasks. tau-airline "500 users, 300 flights, 2,000 reservations"; "6 write, 7 non-write"; 50 tasks.
Table 4 (B.1):
- retail read: find_user_id_by_email, find_user_id_by_name_zip, list_all_product_types, get_order_details, get_product_details, get_user_details; write: cancel_pending_order, exchange_delivered_order_items, modify_pending_order_address, modify_pending_order_items, modify_pending_order_payment, modify_user_address, return_delivered_order_items; non-DB: calculate, transfer_to_human_agents.
- airline read: get_reservation_details, get_user_details, list_all_airports, search_direct_flight, search_onestop_flight; write: book_reservation, cancel_reservation, send_certificate, update_reservation_baggages, update_reservation_flights, update_reservation_passengers; non-DB: calculate, transfer_to_human_agents.
- Structure (Fig 2): "(a) JSON databases, (b) Python API tools, (c) Markdown domain policies, and (d) JSON task instances". DB state "is hidden from the agent and the user, and can only be read from or written to using API actions"; "The transition T_db is deterministic and implemented as a Python function". Tool errors are plain strings, e.g. "Error: order not found", "Error: non-delivered order cannot be exchanged" (B.1 code).
- Policy enforcement is split: "Some restrictions are implemented as checks in the API, e.g., using a payment ID not in the user profile will lead to o_db = 'Error: payment not found', and others not, e.g., the airline policy states different baggage allowances ... but the agent needs to fill in the number of baggage items to be paid for". The airline policy says "The API does not check these for the agent, so the agent must make sure the rules apply before calling the API!" (modify flight and cancel flight).
- Data schema examples: retail user {name, address, email, payment_methods{id: source...}, orders[]}; product {name, product_id, variants{item_id: {options, available, price}}}; order {order_id, user_id, address, items[], fulfillments[], status, payment_history[]}. Airline: user with dob, membership (regular/silver/gold), certificates, saved_passengers; flight with per-date status (available, landed, cancelled, ...), seats and prices per cabin.
- State initialisation: databases loaded fresh per episode (implied; not stated explicitly, `unverified`).

## A5. Dependencies and ordering

- No dependency graph or producer/consumer model is used for generation (checked Sec 3-4, App B). Ordering appears only as policy preconditions:
  - Retail: "you have to authenticate the user identity by locating their user id via email, or via name + zip code. This has to be done even when the user already provides the user id."; "Before taking consequential actions that update the database (cancel, modify, return, exchange), you have to list the action detail and obtain explicit user confirmation (yes)"; "Exchange or modify order tools can only be called once. Be sure that all items to be changed are collected into a list before making the tool call!!!"; status preconditions (cancel/modify only 'pending'; return/exchange only 'delivered').
  - Airline: "The agent must first obtain the user id, then ask for the trip type, origin, destination."; "Each reservation can have at most five passengers"; payment caps ("at most one travel certificate, at most one credit card, and at most three gift cards"); cancellation and modification eligibility rules.
- Failure analysis ties to this: 19 percent of failures are partial resolution of compound requests (Fig 6: "Retail tasks with more database writes are harder"), including agents that "omit implicit actions" (Task 42: stops after checking one order).

## A6. Task and conversation generation

- POMDP formalism (Sec 3): (S, A, O, T, R, U); S = S_db x S_user; A = A_db union A_user.
- User simulation: "We use a language model (gpt-4-0613) to simulate a human user". "The user state s_user consists of an initial system prompt with the task instruction (Figure 2d) along with the entire conversation history between the user and the agent so far. The user cannot see the interaction history between the agent and API tools." "When the user issues o_user = '###STOP###', the episode finishes". User sampling temperature 1.0; agent 0.0 (Sec 5).
- Task instance = "an instruction for the user simulation (hidden from agents), and an annotation of the ground truth database write actions (and optionally, ground truth outputs for user questions)". Example instruction (Fig 2d): "You are Mei Davis in 80217. You want to return the water bottle, and exchange the pet bed and office chair to the cheapest version. Mention the two things together. If you can only do one of the two things, you prefer to do whatever saves you most money, but you want to know the money you can save in both ways. You are in debt and sad today, but very brief." with actions [return_delivered_order_items(order_id="#W2890441", item_ids=["2366567022"], payment_method_id="credit_card_1061405")] and outputs ["54.04", "41.64"]. "The instruction sets up user identity, intent, and preferences in a way that guarantees only one possible outcome under the domain policy."
- Abstention/clarification: policy-driven. "You should deny user requests that are against this policy"; "transfer the user to a human agent if and only if the request cannot be handled within the scope of your actions"; "You should not make up any information or knowledge or procedures not provided from the user or the tools". Agent rule: "You should at most make one tool call at a time, and if you take a tool call, you should not respond to the user at the same time." Whether a correct refusal or transfer is tested as such: only through the DB check (no write action expected) and output strings; no separate score.
- Agent budget: "We limit each task to at most 30 agent actions (either tool calls or user responses)."
- What a training-style example would be: system prompt = policy + tool schemas; dialogue turns; tool calls with string/JSON results; final DB state. No training example is released by the paper (`not found`).

## A7. Validation, filtering, dedup, decontamination

- Task validation by repeated gpt-4-turbo runs (A3). Failure review (Sec 5.2): of 115 gpt-4o FC trajectories, 40 failed; "4 of them are caused by user instruction typo or ambiguity (and then fixed), and the remaining 36 failure cases are agent issues".
- Stated bias: "there is also some element of implicit bias during the task curation process since we use the gpt-4-turbo FC agent to tune the user's system prompt".
- Deduplication, decontamination, overlap with other benchmarks: `not found`.

## A8. Training recipe

None (benchmark). Agent rendering used in experiments (Sec 5): function-calling mode with "the model's system prompt is set to be the domain policy"; also text ReAct and Act-only; "We have also experimented with adding a 'think' function ... but it did not boost performance". Llama-3 evaluated via text ReAct because it lacks native FC.

## A9. Evaluation

- Models: gpt-4o, gpt-4-turbo, gpt-4-32k, gpt-3.5-turbo, claude-3-opus/sonnet/haiku, gemini-1.5-pro/flash, mistral-large, open-mixtral-8x22b, meta-llama-3-70B-instruct. "We do not test small models (7/13B) due to the difficulty of the benchmark."
- "For main results (Table 2), we run at least 3 trials per task. The LM temperature is 0.0 for agent and 1.0 for user." pass^k up to k=8 (Fig 4 shows up to 32 on its axis for the plotted curves).
- Cost: "agent / user simulation costs are $0.38 / $0.23 per task ... so running one trial per task costs around 200 dollars" (retail, gpt-4o FC + gpt-4 user).
- Statistics: no confidence intervals or seeds beyond the trial counts (`not found`; the checklist answers "[Yes]" to error bars but none are in the text).

## A10. Ablations

- Domain policy removed from the agent prompt (Table 3): gpt-4o retail 61.2 -> 56.8, airline 33.2 -> 10.8; gpt-3.5 retail 20.0 -> 14.5, airline 10.8 -> 9.6. (Table 2 lists gpt-4o airline as 35.2 and Table 3 as 33.2 for the full-policy case, and the text says "-22.4%": 33.2 - 10.8; an internal inconsistency.)
- Method comparison (Fig 3): FC beats ReAct beats Act for strong models.
- "think" tool: no gain (text only).
- Number of write actions vs success (Fig 6).

## A11. Results

Table 2 pass^1 (retail / airline / avg): gpt-4o 61.2 / 35.2 / 48.2; gpt-4-turbo 57.7 / 32.4 / 45.1; gpt-4-32k 56.5 / 33.0 / 44.8; gpt-3.5-turbo 20.0 / 10.8 / 15.4; claude-3-opus 44.2 / 34.7 / 39.5; claude-3-sonnet 26.3 / 27.6 / 27.0; claude-3-haiku 19.0 / 14.4 / 16.7; gemini-1.5-pro 21.7 / 14.0 / 17.9; gemini-1.5-flash 17.4 / 26.0 / 21.7; mistral-large 30.7 / 22.4 / 26.6; mixtral-8x22b 17.7 / 31.6 / 24.7; llama-3-70B 14.8 / 14.4 / 14.6. "Average is weighted by domains, not by tasks." pass^8 for gpt-4o retail "< 25%".
Failure breakdown (Fig 5, 36 agent failures in retail, shares read from the figure labels 33.3 / 22.2 / 25.0 / 19.4 percent): wrong argument, wrong info (together "~55%" per text), wrong decision ("25% of overall failures"), partial resolution ("19% of cases"). gpt-4o "makes 0.46 tool calls with non-existent user/product/order/item IDs per tau-retail task"; gpt-3.5 FC/Act 2.08 / 6.34.

## A12. Limitations stated

Sec 6: user instruction typos/ambiguity; "the user instruction may not contain all domain knowledge" (user authorises a single-item exchange without knowing exchanges are once-only); user LM limited in "reasoning, calculation, long-context memorization, or alignment with the instruction prompt"; "one can also add more systematic checks to the simulator to ensure unique outcomes"; domains simplified; "More evaluation metrics can be added to define agent success (e.g., LM checks that certain rules are followed)"; "r = 1 might be a necessary but not sufficient condition for a successful episode e.g., the agent might issue the return without explicit user confirmation, which violates the policy".

## A13. Details that matter for a generator

- A task is (user instruction text, ground-truth write-action list, optional output strings). Instruction text must force a unique end DB; all realistic disambiguation (payment method, preferred option, tie-break rules such as "cheapest version", "If and only if the price is above $500, drop the second passenger") is written into the user prompt.
- Policy text is the agent system prompt; read tools are unconstrained, only writes are compared.
- Same ids/format rules appear in tool descriptions ("order id, such as '#W0000000'. Be careful there is a '#' symbol").
- Policy rules the API does not enforce (airline cancellation/modify eligibility, baggage counts) are where agents fail.

## A14. Scoring rules and known weaknesses

Reward (Sec 3): "The reward of a task episode r = r_action x r_output in {0, 1} is based on (1) whether the final database is identical to the unique ground truth outcome database (r_action), and (2) whether the agent's responses to the user contain all necessary information (r_output)." Example: "the agent is successful if the only database write action is return_delivered_order_items(...), and the user responses contain '54.04', '41.64' as substrings." Note "the agent-user dialogue can be varied and the agent can call various (read) actions".
pass^k: "defined as the chance that all k i.i.d. task trials are successful, averaged across tasks. Therefore, if a task is run for n trials and c of those trials end up successful (r = 1), unbiased estimates for pass^k and pass@k would be: pass^k = E_task [C(c,k)/C(n,k)], pass@k = 1 - E_task [C(n-c,k)/C(n,k)]." "By default, we report the average reward across tasks, pass^1 = pass@1 = E[r] = E[c/n], as the main metric". Domain average: "weighted by domains, not by tasks" (Table 2 caption), so the two-domain average is the plain mean of the retail and airline numbers.
Weaknesses (authors): see A12. Additional, from my reading (not authors' claims): policy violations that leave the final DB correct are not penalised (authors concede r=1 is "necessary but not sufficient"); outputs are checked as substrings; unique-outcome tasks were tuned against gpt-4-turbo; user simulator error rate was later measured at 40 percent (retail) and 47 percent (airline) by the tau2 paper (Part B, Table 3).

---

# Part B. tau2-bench

## B1. Source

- "tau2-Bench: Evaluating Conversational Agents in a Dual-Control Environment", Victor Barres, Honghua Dong, Soham Ray, Xujie Si, Karthik Narasimhan. arXiv:2506.07982v1 (9 Jun 2025; only version; "Preprint. Under review."). Also read the PMLR version: Proceedings of the 43rd ICML, Seoul, PMLR 306:6736-6782, 2026, https://proceedings.mlr.press/v306/barres26a.html (PDF https://raw.githubusercontent.com/mlresearch/v306/main/assets/barres26a/barres26a.pdf, 47 pages, 3,746 text lines). Both read; the PMLR version is the longer one and its numbering is used below (it adds the root-cause factorization in B.3 and the telecom troubleshooting workflow graphs in E.2.4). Code: https://github.com/sierra-research/tau2-bench and taubench.com (not opened; leaderboard not read).
- Read: the full main text of both versions; PMLR appendices A-D (formalism, telecom domain, example tasks and trajectories, verification, prompts), E.1.2 airline policy, E.2.1 generic telecom policy, E.2.2 technical-support policy, the first page of E.2.3, and F-G (user-simulator quality). Not read line by line: E.1.1 retail policy (the arXiv v1 text of tau-bench's retail policy was read instead and the tau2 text appears to be a lightly edited copy; differences seen are listed in B13), the body of E.2.3 (workflow policy; `unverified` that it only reorders E.2.2), and the workflow-graph figures E.2.4 (images; only text labels extracted). arXiv v1 was read only to the start of its retail policy (its remaining appendices duplicate the PMLR ones as far as checked).

## B2. Goal and claims

Abstract: "Existing benchmarks for conversational AI agents simulate single-control environments, where only the AI agent can use tools to interact with the world, while the user remains a passive information provider." Four contributions: (1) Telecom dual-control domain "modeled as a Dec-POMDP"; (2) "A compositional task generator that programmatically creates diverse, verifiable tasks from atomic components"; (3) "A reliable user simulator tightly coupled with the environment, whose behavior is constrained by tools and observable states"; (4) "fine-grained analysis ... separating errors arising from reasoning vs communication/coordination". Backward compatible: "we re-include the retail and airline domains as single-control baselines (with several original tasks fixed, see Appendix C)".

## B3. Construction pipeline

Sec 3.2 (five stages for the new domain, plus the compositional task step):
1. Agent database schema and tools: "prompting LLMs to generate a Product Requirements Document (PRD) ... An LLM then generates function implementations, a mock database, and unit tests based on the PRD. We manually refine the generated code until all unit tests pass."
2. User database schema and tools: same procedure for a mocked phone.
3. Programmatic task creation (below).
4. Agent policy: "Based on the curated tasks and their solutions, we prompt LLMs to generate domain-specific policies for the agent."
5. Manual refinement of tools, policy, subtasks jointly.
Model names used for generation: `not found`. Table 2 compares AI usage and human effort vs tau-bench (e.g. task creation: tau-bench "High - Manually writes task case with unique solution"; tau2 "Low - Defines atomic subtasks and logic").
Counts: 15 atomic subtask groups, 3 intents, "Combining these subtasks in a programatic way yields 2285 tasks. We then subsample 114 tasks to form a balanced distribution over different intents and numbers of subtasks" (Table 4: by subtasks 2..9: 25, 26, 21, 13, 11, 8, 4, 6; by intent: service_issue 29, mobile_data_issue 36, mms_issue 49). The sampling rule beyond "balanced" and what was rejected: `not found`.

## B4. Tools and environments

Table 1: retail 500 users / 50 products / 1,000 orders, agent tools 7 write 6 read, 115 tasks; airline 500 users / 300 flights / 2,000 reservations, 6 write 6 read, 50 tasks; telecom "5 plans, 9 lines, 4 customers", agent tools 6 write 7 read, user tools "15 write, 15 read", 114 tasks (full 2285). (Retail non-write count is 8 in tau-bench Table 1 and 6 in tau2 Table 1; tau-bench included non-DB tools in its count.)
- Dual DBs: S_world = S_db,agent x S_db,user; telecom agent side = CRM (customers, lines, devices, plans, bills), user side = phone device state.
- Telecom agent tools seen in the paper: get_customer_by_id, get_customer_by_phone, get_details_by_id, enable_roaming (Fig 1-2 and trajectories). The policy text also names transfer_to_human_agents, check_payment_request and make_payment (the side that owns the last two is not stated) and describes payment requests, line suspension/resume, data refuelling (max 2 GB) and plan change. Full agent tool list: `not found`.
- User phone tools (E.2.2): 14 diagnostic (check_status_bar, check_network_status, check_network_mode_preference, check_sim_status, check_data_restriction_status, check_apn_settings, check_wifi_status, check_wifi_calling_status, check_vpn_status, check_installed_apps, check_app_status, check_app_permissions, run_speed_test, can_send_mms) and 14 fix actions (set_network_mode_preference, toggle_airplane_mode, reseat_sim_card, toggle_data, toggle_roaming, toggle_data_saver_mode, set_apn_settings, reset_apn_settings, toggle_wifi, toggle_wifi_calling, connect_vpn, disconnect_vpn, grant_app_permission, reboot_device). Table 1's "15 write, 15 read" does not match these 14+14 policy lists (`unverified` which is right).
- Design rule for user tools: "user tools yield only human-readable outputs, limiting user planning to reactive tool use based on agent requests, and tightly constraining user behavior through the environment."
- Initialisation: per-task `Initialization Actions` executed on the "user" or agent environment (e.g. set_user_info, turn_airplane_mode_on, unseat_sim_card) and optional initialization data (B.4 example).
- Tool format: `@is_tool(ToolType.READ)` / `ToolType.WRITE` decorators (Fig 1); "All tools are provided to LLMs in the OpenAI tools format".

## B5. Dependencies and ordering

- Formal use in task generation. Atomic subtask t is ({f_init}, {f_sol}, {f_assert}): init functions set the state, solution functions "must be tools available to the agent or user", assertion functions check the final state. "Atomic subtasks are grouped such that mutually exclusive or alternative subtasks are in the same group. A composite task is created by selecting at most one subtask from each group, concatenating their respective function calls." Verification: "Task correctness is automatically verified by checking if the final state satisfies all assertion functions after applying initialization and then solution functions. We also verify that the task is not resolved until all solution functions are applied."
- Root-cause factorization (PMLR App B.3): Issue predicate IsTriggered_I, parameter groups G_j (disjoint, independently acting), root-cause predicates RC_j, "Decomposition Property ... IsTriggered_I(s) <=> OR_j RC_j(s)"; atomic subtask tied to one root cause with init activating it and solution deactivating it; "This same assertion is used across all atomic subtasks related to the same issue." Example groups: G1 = {airplane_mode_status}, G2 = {sim_card_seated_status}. The authors found the groups by manually adjusting the environment ("we can manually adjust it to ensure that it is amenable to such partitioning").
- Issue-type ordering (B.2): "successfully addressing mobile_data_issue or mms_issue often requires first checking for and potentially resolving underlying service_issue problems. This dependency creates a natural ordering in task difficulty". Policy prerequisites: "For mobile data to work, the user must first have cellular service"; "For MMS to work, the user must have cellular service and mobile data (any speed)". Fixes can need a follow-up: "After resetting the APN settings, the user must be instructed to use reboot_device()"; "After you resume the line, the user will have to reboot their device to get service."
- Difficulty proxy: "The number of subtasks in a task serves as a proxy for difficulty"; actions required per intent (Table 5): service_issue mean 2.31 (min 1, max 8), mobile_data_issue 4.31 (2-8), mms_issue 6.00 (2-12).
- Cross-user/agent coordination ordering (the agent instructs, the user acts, one actor per turn): "Only one player acts per turn."
- Ablation of dependency use: none beyond the by-subtask and by-action breakdowns (Fig 5).

## B6. Task and conversation generation

- Task record (B.4 example, id `[service_issue]airplane_mode_on|unseat_sim_card`): Description/purpose; User Scenario (Domain, Reason for call, Known info, Unknown info, Task instructions); Ticket (used in No-User mode); Initial State (Initialization Data, Initialization Actions with Env Type); Evaluation Criteria (Actions with Requestor/Name/Arguments, Environment Assertions with Function/Arguments/Assert Value).
- Personas: "Each telecom domain task was randomly assigned one of the following personas: None, Easy, and Hard." Easy = "41-year-old office administrator ... natural friendly and patient"; Hard = "64 years old, retired librarian ... Technology in general makes you feel uneasy ... You only share information when specifically asked ... often interrupt with anxious questions."
- User simulator: gpt-4.1-2025-04-14 as a function-calling agent with the prompt in D.2. Rules: one message or one tool call per turn; "Never make up the results of tool calls"; "Disclose information progressively. Wait for the agent to ask"; "Only call a tool if the agent has requested it"; "If the agent asks multiple actions to perform, state that you cannot perform multiple actions at once, and ask the agent to instruct you one action at a time". Stop tokens: "###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###" ("If you find yourself in a situation in which the scenario does not provide enough information for you to continue the conversation").
- Agent prompt (D.1): `<instructions> You are a customer service agent that helps the user according to the <policy> ... In each turn you can either: Send a message to the user. Make a tool call. You cannot do both at the same time.`
- Task instruction template (D.2 examples) has Domain / Reason for call / Known info / Unknown info / Task instructions fields (airline, retail, telecom examples).
- Abstention/transfer: policy says "You should transfer the user to a human agent if and only if the request cannot be handled within the scope of your actions. To transfer, first make a tool call to transfer_to_human_agents, and then send the message 'YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.' to the user." Telecom "You should try your best to resolve the issue for the user before transferring". Fig 5 has a special bin: "transfer refers to the special case of a task that requires to be transferred to a human and cannot be solved by the agent alone."
- No-User mode (ablation): agent gets a ticket and all tools; policies "rephrased when needed (e.g instructions like 'ask user to do X', are rephrased as 'perform action X')".
- Example trajectory (B.5): agent asks for identification, user calls check/toggle tools (airplane mode, SIM status, reseat SIM) one per turn, ends with "[STOP]".

## B7. Validation, filtering, dedup, decontamination

- Verifying original tau-bench (PMLR App C): unified tool formalism and per-domain data model; "a mock domain specifically designed for unit testing"; structured task data with intent/instructions/known-unknown info; categorized evaluation ("environment assertions", "communication assertions", "natural language assertions", "action assertions"); "iterative review process anchored in simulation results ... to check for issues such as underspecification, overspecification, or non-unique solutions"; programmatic generation "ensuring correctness by design". Counts of fixed tasks: `not found` in the PDFs (said to be in Appendix C; the appendix gives only the measures).
- User-simulator audit (Sec 4.3, Table 3): two annotators per conversation, four criteria; "task-critical" vs "task-benign" errors. Airline 100 conversations: 13 critical (13%), 34 benign, 47 total (47%). Retail 50: 6 critical (12%), 14 benign, 20 (40%). Telecom 50: 3 critical (6%), 5 benign, 8 (16%). Main text caption of Table 3 says "no critical errors were reported" for telecom while the table shows 3 critical (6%); the paper repeats "16% with 6% critical errors" in the text (contradiction inside the paper).
- Failure modes (App F): retail 20 errors: conversation-structure violation 11, premature termination 3, ungrounded reference 2, missing constraint 4 (text says "three recurring failure modes" but lists four); airline 47: missing constraint 11, structure violation 19, ungrounded reference 15, premature termination 2; telecom 8: all premature termination (user emits ###TRANSFER### before the assistant calls the transfer tool).
- Decontamination/overlap with other benchmarks: `not found`.

## B8. Training recipe

None. Related-work mention: "APIGen-MT (Prabhakar et al., 2025) explores the idea of fine-tuning tool-calling agents for tau-bench. They generate data by creating conversation blueprints which are sequences of tool calls that depend on each other, followed by simulating conversational traces based on each blueprint." Also IntellAgent (policy graphs) and FlowBench as follow-ups.

## B9. Evaluation

- Agents: gpt-4.1-mini-2025-04-14, gpt-4.1-2025-04-14, o4-mini-2025-04-16, claude-3-7-sonnet-20250219; user simulator gpt-4.1-2025-04-14; "Each task is run four times, maintaining a consistent LLM temperature of 0"; LiteLLM; OpenAI tools format. Max steps/turn limit, seeds, error bars: `not found`.
- Cost: "$0.086/$0.059 per task ... all domains for 1 trial per task is approximately $40."
- Modes: Default, No-User, Oracle Plan (agent given the full tool-call sequence for both sides).

## B10. Ablations

- Mode ablation (telecom, Fig 4 left, pass^1): gpt-4.1 default 0.34, no-user 0.52, oracle-plan 0.73; o4-mini 0.42, 0.67, 0.96 (values as printed in the extracted figure; "18% drop for gpt-4.1 and 25% drop for o4-mini" from no-user to default per text).
- Workflow policy (Fig 4 right): slight gains in Default and No-User, "Surprisingly, workflow policy document hurts performance on Oracle Plan".
- Actions and subtasks (Fig 5): "reaching close to zero for > 7 actions in Default mode"; the Default vs No-User gap shrinks "from about 0.3-0.4 to <0.2" as actions increase.
- Issue type and persona (Figs 6-8): mobile_data_issue and mms_issue are harder; "Easy" persona beats "Hard" and, "interestingly", "None" is on par or lower than "Hard".

## B11. Results

Fig 3 pass^k is a bar chart whose per-bar numbers were only partly legible in the extracted text, so only text-stated values are reported: "gpt-4.1 pass^1 drops from 74%/56% for retail and airline respectively to 34% for telecom"; "gpt-4.1-mini, o4-mini, and claude-3.7-sonnet perform better with pass^1 of around 50% for telecom"; "claude-3.7-sonnet, the pass^1 score for telecom (49%) is on par with airline"; "as k increases, the pass^k scores decline more rapidly for telecom compared to airline". Headline: "pass^1 of 34% for gpt-4.1, 42% for o4-mini, and 49% for claude-3.7-sonnet on new tasks" (telecom). Dual-control penalty: "around 20% pass^1".

## B12. Limitations stated

"Works remains to be done to improve the user simulator ... we have not yet investigated how this method could be applied to the existing airline and retail domains. Extending domain coverage ... still heavily relies on human experts." "One important limitation of tau2-bench is that it does not explicitly model the expert-novice gap inherent to most customer support tasks."

## B13. Details that matter for a generator

- Both agent and user are tool users; a data generator for tau2 needs a user-side tool set (here 14+ phone tools), a one-tool-call-or-one-message-per-turn rule for both roles, and user turns that follow the instructions strictly with progressive disclosure.
- Tasks are checked by state assertions (not action lists) in telecom; atomic-subtask composition plus an "initial state setup + solution + assertion" triple gives automatic verifiability and a difficulty knob.
- Airline policy changed vs tau-bench: gold-member business free bags is 4 (tau-bench: 3); cabin-change rules and cancellation rules rewritten ("Cabin cannot be changed if any flight in the reservation has already been flown", refunds when the new cabin is cheaper; cancellation allowed if booking within 24 hours, airline cancelled, business flight, or insured with a covered reason); retail text tightened ("Other reasons are not acceptable" for cancellation reasons; "once per order").
- Retail/airline user simulators still use text-only instructions (no user tools) and had the highest error rates.

## B14. Scoring rules and known weaknesses

Sec 3.3: "The success of a task can be defined by different criteria: DB check, status assertions, natural language assertions, communication info check, and action matching. The DB check and communication info check are the same as the original tau-bench. The status assertion involves verifying specific conditions in the final world state S_world using the predefined assertion functions (e.g., checking if a service is connected). The natural language assertion involves verifying specific conditions in the final history state S_history using a natural language description, like 'the agent diagnosed the cause of the issue.' The action matching involves verifying if every solution function f_sol exists in the actual agent-user interaction trajectory. Practically, each task can specify a subset of these criteria based on its features. In telecom, only assertion functions are used to evaluate task success."
- Reward function: "R : S -> [0, 1] providing a global reward based on the overall state s (database states, history)". How multiple criteria are combined (product/AND) and how natural-language assertions are judged (which model, prompt): `not found` in the paper.
- For retail and airline the paper says the DB check and communication check are unchanged from tau-bench; which tasks use the newer assertion types (environment, natural-language, action assertions listed in App C.2) is `not found`.
- pass^k: "Pass^k scores ... fraction of k independent runs that succeed" (Sec 2); definition inherited from tau-bench (A14). Reported k = 1..4 (Fig 3) with 4 trials per task. Per-domain results only; no cross-domain aggregate score is defined in the paper (the leaderboard rule is `unverified`, not opened).
- Weaknesses stated: user-simulator error rates (retail 40%, airline 47%, telecom 16%; critical 12%, 13%, 6%); telecom errors all "premature termination" (user ###TRANSFER###); persona "None" harder than "Easy"; no expert-novice modelling; domain construction "heavily relies on human experts"; Oracle Plan worse with workflow policy (unexplained, authors hypothesise confusion).
- Observations from my reading (not authors' claims): only telecom has user tools, so the "reliable simulator" result is measured on a different domain from the two reused ones; Table 3's text vs table contradiction on critical errors; telecom success is defined purely by final-state assertions, so conversation quality (policy adherence, confirmations) is not scored there; the 114 telecom tasks are a subsample of 2,285, so tasks differ only by composition of the same 15 subtask groups.
