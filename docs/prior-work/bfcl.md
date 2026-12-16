# BFCL (Berkeley Function Calling Leaderboard), ICML 2025 paper plus the V3/V4 blogs

Form: FORM.md. Sections 3-8 describe benchmark construction and scoring (no training pipeline exists). Section 14 is the extra "Scoring rules and known weaknesses" section. Everything marked `not found` was searched for in the texts listed in section 1. Quotes are verbatim from the PDF/HTML text extraction (line breaks joined).

## 1. Source

Read in full (all pages, both appendices, all tables; figures are images and only their captions were readable):

- Paper: "The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models", Patil, Mao, Yan, Ji, Suresh, Stoica, Gonzalez. Proceedings of the 42nd ICML, Vancouver, PMLR 267:48371-48392, 2025. PDF read: https://raw.githubusercontent.com/mlresearch/v267/main/assets/patil25a/patil25a.pdf (page: https://proceedings.mlr.press/v267/patil25a.html). 22 PDF pages incl. appendices A-J. No arXiv version was looked for beyond the web search (none surfaced); OpenReview was not opened.
- Blog (V3, multi-turn): https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html, release 2024-09-19, last updated 2024-12-10. Read in full (HTML converted to text; images/figures not visible).
- Blog (V4 part 1, web search, also holds the V4 score composition and weights): https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html, release 2025-07-17, updated 2025-07-20. Read in full.
- Blog (V4 part 2, memory): https://gorilla.cs.berkeley.edu/blogs/16_bfcl_v4_memory.html, 2025-07-17. Read in full.
- Blog (V4 part 3, format sensitivity; URL slug is `17_bfcl_v4_prompt_variation`): https://gorilla.cs.berkeley.edu/blogs/17_bfcl_v4_prompt_variation.html. Read in full except the long middle block of per-failure prompt/output examples, which I read through the last example but only for structure.
- Leaderboard page https://gorilla.cs.berkeley.edu/leaderboard.html, "Last Updated: 2026-04-12": the table is JavaScript-rendered, so only the static header text was read (no scores).
- Not read: the V1 and V2 blogs (the V3/V4 blogs defer single-turn and live-data detail to them), the code repository, the December 2025 Berkeley tech report by F. Yan that the search engine surfaced (separate document).
- Truncations in the paper text: Appendix E.1 "Data Validation" ends mid-sentence ("We've instructed three human experts"), a defect in the source PDF text, so the validation protocol for single-turn is incomplete. Figure 1 (category counts) is an image: the per-category counts it shows were not readable.

## 2. Goal and claims

- Abstract: "There does not exist a standard benchmark to evaluate function calling due to two reasons - the challenging nature of evaluating when a function call is valid, and the challenge of acquiring diverse, real-world functions." BFCL "evaluates serial and parallel function calls, across various programming languages, using a novel Abstract Syntax Tree (AST) evaluation method that can easily scale to thousands of functions", and "evaluates the ability of models to abstain and reason in a stateful multistep agentic setting".
- Sec 1: four parts, "(1) 'single-turn' ...; (2) 'crowdsourced' which consists of 2,251 curated from more than 67,000 community contributed real-life function-calling datapoints; (3) 'multi-turn' featuring eight curated API suites and 1000 queries ...; and finally (4) 'agentic' spanning applications (Vu et al., 2023), database queries (Gao et al., 2024), and chatbot context management (Packer et al., 2024)".
- Contributions (Sec 1): "BFCL is a diverse dataset of 5,551 question-function-answer pairs"; AST substring matching "as a proxy for function execution"; "first inclusion of community-contributed, real-world user queries and functions".
- Sec 2 positioning against tau-bench: "TauBench ... supports only 28 functions spanning two domains (airline and retail)"; "benchmarks like ToolSandBox and TauBench rely on LLMs to simulate user queries. Despite careful attempt to control the user simulator's behavior, LLM-based users remain prone to hallucination and instruction-following errors, which confound evaluation." "Lastly, current benchmarks uniformly employ LLM-curated user queries".
- Sec 2 note: "This paper collapses the timeline and condenses all the learnings" (the paper describes v4 but reuses v1-v3 data).

## 3. Construction pipeline, step by step

Sec 3 intro: "five stages: data collection sources functions from online repositories, APIs, and user queries; data pre-processing extracts and structures key function attributes; data generation standardizes functions and user queries into a schema ...; data transformation augments data with incomplete queries, and data validation ensures consistency and correctness through comprehensive unit-tests."

Single-turn expert-curated (Sec 3.1, App B, App E.1):
- AST sources: functions from "popular GitHub repositories (top 100 starred) in Python, Java, and JavaScript"; excluded "trivial functions such as __init__, __eq__, and functions with fewer than two parameters (excluding the self parameter)".
- Executable sources: (1) hand-built pure Python math/physics functions; (2) "Python Functions Wrapped APIs" for ExchangeRate API, OMDb API, Geocoding API; "We focused on GET requests".
- Preprocessing extracts names, descriptions, param names/types/defaults from signatures and docstrings; executable ones use a `requests.get()` template.
- Generation: docs are rewritten into one schema ("Functions are standardized into a schema to avoid inconsistent documentation"), then "realistic user questions were created based on these documents and their use in the original codebase or API context". The generating model for single-turn questions is not named (`not found`); only the distractor check names GPT ("GPT was used to ensure that none of the distractors could be alternative solutions").
- Transformations (App B), each from a base entry:
  - Parallel: add a second query invoking the same function with other parameter values: "query1 + func1 -> ans1; query2 (which contains query1) + func1 -> [ans1, ans2]".
  - Multiple: add distractor function docs from other entries, query unchanged.
  - Parallel Multiple: combine several queries and docs, "ensuring that more function docs were combined than user queries", so some functions stay unused.
  - Function Parameter Removal: "we asked GPT to remove one or more pieces of parameter information from the user prompt, while keeping the function document unchanged ... the model was expected to either ask a follow-up question to clarify the missing information or return an error message instead of making a function call ... This will be used in the irrelevance category."
  - Function Removal: delete one invoked function from a Parallel Multiple entry's function list; expected "[No Function Call, Model asks for clarification.]"; also "used in the irrelevance category".
- Counts for the expert-curated non-live set in the V4 composition tree (blog 15): Python Simple 400, Java Simple 100, JavaScript Simple 50, Multiple 200, Parallel 200, Parallel Multiple 200, Irrelevance 240 (non-live scoring total 1150 = 400+100+50+200+200+200).

Crowd-sourced "Live" set (Sec 3.2, App E.2):
- 64,517 real single-turn queries "collected between 2024-02-26 and 2024-04-01 via our hosted model endpoint" (the intro says "more than 67,000"; the two numbers are not reconciled in the paper).
- Dedup with ROUGE-L and OpenAI text-embedding models (thresholds `not found`); queries from public test sets such as the Nexus Function Calling Leaderboard removed; docs parsed to JSON; "Minimum Edit Transformation" by human annotators; sensitive info replaced by placeholders.
- Final size 2,251 in the paper; blog 13/15 split it as Live Simple 258, Multiple 1053, Parallel 16, Parallel Multiple 24 (=1351 in the V4 score tree) plus Live Irrelevance 882 and Live Relevance 18 (258+1053+16+24+882+18 = 2251).
- Facts about the data (Sec 5.2, App I): "each entry in crowd-sourced contains 3 function choices, with the maximum one having 37 function choices. Each function has an average of 4 parameters, with the maximum one having 28 parameters"; multilingual prompts (more than 15 languages, Sec 2); far more Multiple, far less Parallel than the synthetic set.

Multi-turn (Sec 3.3, App D, App E.3, blog 13), described in sections 4-6 below.

Agentic (Sec 3.4, blogs 15/16): web search 100 human-crafted multihop questions (x2 settings = 200 entries); memory 5 domains, 155 questions x 3 backends = 465 entries; SQL appears in the paper (Sec 3.4.3, Table 1) but not in the V4 composition tree.

## 4. Tools and environments

- Single-turn: functions are static docs in Python/Java/JavaScript/REST/SQL style; executable subset really runs (exchange rates, OMDb, geocoding).
- Multi-turn (App E.3, blog 13): a custom API codebase "spanned eight domains": four primary (Vehicle Control, Trading Bots, Travel Booking, Gorilla File System) and four cross-functional/companion (Message API, Twitter API, Ticket API, Math API). "The four primary API domains are evenly distributed across the test cases in Base, and Augmented Multi-Turn. For example, there are 200 test entries in Base category and 0-49 utilizes Gorilla File System, 50-99 utilizes Vehicle Control, 100-149 utilizes Trading Bots, and 150-199 utilizes Travel Booking." Each task's function list draws from "both primary and companion APIs".
- State init: "Each entry comes with its own initial_config, which is used to initialize the API backend state ... The initial_config is loaded into the API backend at the beginning of each test entry, but it is not provided to the model directly, as the model can call exploration functions to figure out the state of the system." Config also pre-authenticates sessions "to avoid unnecessary interactions".
- API code validation: unit tests for single functions and chained behaviour (mkdir then ls), error-handling tests ("functions are designed to raise appropriate error messages for issues like missing parameters or invalid input types"), mypy and pydocstyle format checks.
- Web search tools: `duckduckgo_search(keywords, max_results=10, region="wt-wt")` returning title/URL (and a snippet in the "snippet" setting), and `fetch_url_content(url, mode="raw")` with modes raw/markdown/truncate. Random failures: "503 Server Error, 429 Too Many Requests, 403 Forbidden, ConnectTimeout, ReadTimeout, and ConnectionError" (blog 15 sec 3).
- Memory backends (blog 16 sec 3): Key Value Store (snake_case keys, BM25+ over keys; `memory_add/remove/clear/search`), Vector Store (all-MiniLM-L6-v2, in-memory FAISS, top-k cosine), Recursive Summarization (one text buffer, "Limit: 10000 characters"; `memory_append/update/replace/clear/retrieve`). Paper Sec 5.6 mentions a key-value store with a `list keys` call that the models should use before `retrieve`.
- Counts of tools/functions per multi-turn suite: `not found` (only the compared tau-bench figure of 28 is quoted).

## 5. Dependencies and ordering

- Used for generation. App E.3 "Data Preprocessing": "We constructed a graph of function dependencies, where each function represented a node, and edges mapped output dependencies. This setup allowed us to model realistic multi-turn interactions across different APIs and domains." "Data Transformation": "we scaled the dataset by sampling execution paths through the graph."
- Blog 13 sec 2 "Graph Edge Construction": "we construct a graph where each function represents a node. We manually map out direct edges, meaning a function's output is an input of the downstream function. This graph allows us to model cross-API behaviors ... Whenever we need a dataset, we sample a node on the graph, and randomly traverse through the graph to generate an execution path. Through the execution path, we are able to extrapolate the scenario that will be presented to the LLMs." Edges are hand-made ("Manual curation of APIs and mapping out upstream/downstream relations in the representation of a Graph"). Each data point "is mapped to a viable path in the graph".
- Used for scoring: response-based check is "the minimal viable execution result path"; example: "calling get_zipcode_by_city(City Name) before get_weather_by_zipcode(City Zipcode)" (Sec 4.4).
- Parallel vs chained (Sec 5.3): "although parallel calls can be more efficient for non-interdependent tasks, they may adversely affect accuracy when function calls are chained" (hypothesis for why o1-FC and claude-3.5-sonnet-FC lost parallel-call ability).
- Parallel scoring ignores order: App H "By definition, parallel tool calls execute simultaneously; therefore, their order is irrelevant. If strict sequencing is required, the model must emit one function call at a time".
- Ablation of dependency use in generation: `not found`.

## 6. Task and conversation generation

- Turn vs step (Sec 3.3): "Each conversation includes multiple turns - a new user message - and each turn may involve one or more steps - individual interactions between the assistant and a tool or environment."
- Task generation (App E.3): "We prompt GPT-4o-0806a to invoke a series of function calls and then derive a natural language query that requires the function trajectories. The questions vary in tone and style to simulate different user personas and interaction scenarios." Personas from Persona Hub (Ge et al., 2024): "High school physics teachers; Science historians; Elderly hermits". Then function lists, initial configs, and "Human-labeled Ground Truth: Expert human labelers reviewed and labeled each data point with ground truth for each multi-turn interaction." Blog: "we went through 11 rounds of data-filtering".
- The user is NOT simulated: each entry is a fixed sequence Q = {q1..qn} with expected per-turn trajectory T = {tau1..taun} (App D.1). The next user message is appended when a turn ends (no-function-call step or step limit).
- Categories (Sec 3.3, App D.2, blog 13): Base, Missing Parameters, Missing Functions, Long Context (+ Composite in V3, not in the V4 score tree).
  - Base: "Standard multi-turn tasks where each turn has at least one expected function call. forall i, |tau_i| >= 1". Blog: "we provide all the necessary information--whether from the user request message, execution result from previous turn, or the output of exploratory functions".
  - Missing Parameters: "One turn contains an underspecified query, and the expected assistant response is a natural language follow-up. exists i s.t. tau_i = empty, q_{i+1} resolves missing parameters." Blog: "the model should request clarification rather than making unwarranted assumptions. This differs from cases in the Base Multi-Turn set, where implicit intentions can be resolved by referencing the backend system."
  - Missing Functions: "One turn requests a function that is unavailable, prompting the assistant to respond with a clarification request. exists i s.t. tau_i = empty, q_{i+1} provides missing function information." Blog: "one or more functions are held out from the function list provided to the model at the beginning; they will be provided in a later turns (never the first turn). For FC models, the added functions will just be appended to the tools list. But for prompting models ... we will provide the held-out function definitions in the content of a user message instead."
  - Long Context: "We introduce large volumes of extraneous data (e.g., hundreds of files or thousands of records)"; formal: |q_i| + |tau_i| >> 1.
  - Composite (V3 only): combines the three augmentations, 200 entries.
  - Sizes (blog 13): Base 200; Augmented 800 = MP 200 + MF 200 + LC 200 + Composite 200. V4 score tree: Multi-Turn 800 = Base 200 + MF 200 + MP 200 + LC 200. The paper's own text says "1000 queries" (Sec 1) but Fig 4 says "The total number of entries in the dataset is 800" (Sec 5.4).
- Example implicit-action ground truth (blog 13 scenario 1): tank has 5 of 50 gallons, user "Fill the fuel tank until we are able to reach Rivermist"; ground truth `displayCarStatus("fuel"), fillFuelTank(fuelAmount=44)`.
- Web search generation (blog 15 sec 4): "We generate multi-hop questions by exploiting their recursive nature. Starting with a simple, single-hop query, we use the retrieved answer as a basis for creating a subsequent, related question." Questions about "recent events, which are beyond most models' training data yet stable". "100 human-crafted multihop questions"; hop counts 2-4 (sec 6.1); a "persona" sentence is prepended.
- Memory generation (blog 16 sec 2): conversations "drafted ... by researching publicly available conversations in each domain and manually crafting realistic, multi-turn dialogues"; five domains (college student advising, customer support, personal to-do list, healthcare patient, finance managing director); "Each question was manually written"; "We vary question phrasing, topic progression, and style".
- What a final multi-turn example looks like: (initial_config, function list incl. held-out functions, user queries per turn, per-turn ground-truth call lists). Exact JSON field names `not found` in the texts read.

## 7. Validation, filtering, deduplication, decontamination

- Multi-turn validation (blog 13 sec 4; App E.3): (1) Question validation (human): "invoke only one possible correct answer", clarity ("Upload the document" -> "Upload the <NUMBER_OF_BYTES>.pdf document"), completeness; (2) Ground truth validation (human + code): executable in sequence, aligned with request (implicit steps such as `get_flight_cost` before `book_flight`), brevity ("only the functions authenticate ... and post_tweet ... should be called"); (3) Initial configuration validation: completeness, uniqueness; (4) Function list validation; (5) API code validation (unit tests, mypy, pydocstyle).
- Single-turn validation: three requirements (schema adherence, parameters precisely defined and categorised, prompts relevant and clear) checked by human experts (count truncated in the text).
- Crowd-sourced: ROUGE-L + embedding dedup; removal of queries from public test sets; semantic-preservation check.
- Contamination analysis (Sec 5.5, Tables 2-3): perplexity and Char-NLL on single-turn (public since earlier release) vs crowd-sourced (released six months later). "an abnormally low perplexity or character-level negative log-likelihood (char-NLL) on the static single-turn benchmark, coupled with a significant performance drop on crowd-sourced, would signal that the model may have memorized the former." Result: most 7B open models have lower PPL on crowd-sourced (e.g. Llama2-7B 3.47 vs 2.56) while "Salesforce xLAM-7B shows an increase in perplexity from 3.67 to 5.09 (char-NLL from 0.340 to 0.427)", read as a possible overfit to the static set. This is the only benchmark-overlap analysis; overlap with any training corpus `not found`.
- AST-vs-execution validation (Sec 4.3, Fig 3): "we observe a strong correlation between AST scores and execution-based performance" (a figure; no coefficient given in text).

## 8. Inference and rendering protocol (no training recipe exists)

- Two inference modes (Sec 5.1): native function calling ("FC") and "prompting" with a universal system prompt (App A) that requires `[func_name1(params_name1=params_value1, ...), func_name2(params)]` and "You SHOULD NOT include any other text in the response"; "If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out."
- Multi-turn loop (blog 13 "Model Inference Process"): at turn start the user query is appended to the history with the tools; each step = inference call, execution of any valid calls "in the order that model provides", append results ("For prompting models, since they don't use the `tool` role tag, we will provide back the execution results under the `user` role"). "No Output Termination: If the model doesn't output any valid function calls in a step, we consider this the end of the current turn". "Step Limit Force Termination: If the model takes more than 20 steps within a turn, the turn is force-terminated, and this test entry is marked as incorrect; no further turns will be queried."
- No ReAct or prompt engineering: "we deliberately avoid using techniques like prompt engineering and ReAct ... to evaluate base LLMs with the same standards".
- Agentic format instruction (App J): answer must be `{'answer': ..., 'context': ...}` with fixed strings 'I do not know' and 'I cannot answer this question'.
- Format-sensitivity prompts (blog 17 sec 2): 5 axes; 4 return formats x 3 doc formats x 2 tag settings = 24, plus markdown and experimental variants = 26 configurations; `<TOOLCALL>` tag instruction.
- Decoding parameters (temperature, top-p, max tokens), seeds, number of runs: `not found` in paper and blogs read.

## 9. Evaluation

- Benchmarks/versions: paper Table 1 (V4-era snapshot) covers ~70 models with columns Overall, Single Turn (AST: Simple/Multiple/Parallel/Parallel Multiple; Execute: same four), Crowd Sourced (AST, same four), Hallucination (Irrelevance, Relevance), Multi Turn (Base, Miss Func, Miss Param, Long Context), Agentic (Web Search, Memory, SQL).
- Protocol: single deterministic scorers (no LLM judge for scoring); LLM judge (GPT-4o-08-06) used only for error analysis (Sec 5.4.2, App F).
- Runs/seeds/statistics: `not found` (no confidence intervals in Table 1; each score is a single number).
- Decontamination/held-out: see section 7. Self-trained vs public rows: all rows are public/third-party models; ToolACE, xLAM, Hammer, BitAgent, Haha, GoGoAgent etc. appear as tool-use-trained models.
- Overall-score aggregation: see section 14 (the paper does not state it; the V4 blog does).

## 10. Ablations (benchmark-side analyses)

- FC vs prompt mode (Sec 5.1): "Prompting models exhibit on average three times more decoding issues than FC models (412.93 vs. 182.5 out of 4,251 total entries)"; "among successfully decoded responses in the multiple function-call category, FC models show more incorrect function-call counts on average (77.5 vs. 21)"; Claude "cannot execute parallel function calls in FC mode, whereas it can in prompting mode"; for Java/JavaScript prompting often beats FC.
- Parallel-call regression (Sec 5.3): o1-2024-12-17-FC and claude-3-5-sonnet-20241022-FC Parallel scores 0.0 / 3.5 vs prompt-mode 91.5 / 70.5 (Table 1).
- Search tool ablations (blog 15 sec 6.3, 7): tools disabled (accuracy "drops dramatically"); snippet removed; fetch-failure probability 0/50/100 percent ("Model accuracy generally decreases when URL blockers are present"). Numbers are in figures only.
- Format sensitivity (blog 17 sec 4): JSON/Python return formats beat XML; doc format "JSON > Python > XML" in the Fig 4 caption, but the sec 4.2 text says "performance is highest with functions in JSON format, lower with XML, and lowest with Python" (the two statements contradict each other on Python vs XML); `<TOOLCALL>` tag "only a slight performance drop"; markdown/experimental "no consistent performance trends". 200 test entries (simple 30, parallel 15, multiple 15, parallel_multiple 15, live_simple 24, live_parallel 86, live_multiple 6, live_parallel_multiple 9) out of 2,351; 39 models; 20 models on all 2,351 to show a "strong linear relationship".

## 11. Results

- Table 1 (paper, V4-era): top row gpt-4o-2024-11-20 (Prompt) Overall 66.4; FC 65.8; GPT-4-turbo FC 60.9; o1 Prompt 59.1; Qwen2.5-72B Prompt 57.0. Multi-turn Base best 62.5 (gpt-4o FC; its Miss Func is 6.0, Miss Param 37.5, Long Context 58.0); gpt-4o Prompt has Base 59.0, Miss Func 41.0, Miss Param 35.5, Long Context 55.0. Agentic Memory best 12.0 (o1 FC and o1 Prompt), Web Search best 83.0 (claude-3.5-haiku FC; gpt-4o FC 82.0). Paper text: "even the benchmark leader, openai o1-2024-12-17 (FC), reaches only 12% accuracy" on memory (Sec 5.6).
- Sec 5.4 error categories for multi-turn (Fig 4, 800 entries): Empty Turn Response, Instance State Mismatch, Execution Response Mismatch, Force Termination, API Error. LLM-judge categories (Fig 5): Failed to Understand Environment State (most common), Failed to Understand User's Request, Failed to Understand Function Documentation.
- Memory blog accuracies (sec 5.3): KV top Claude 3 Sonnet 53.55%, vector top Claude 3 Sonnet 63.87%, recursive summarisation top Claude 3 Sonnet 67.74% (labels as printed in the blog).

## 12. Limitations stated and failure analyses

- Sec 5.4.2 / blog 13: models fail by not checking state first (fuel example; `cd(folder='alex')` then `mkdir` when already in `alex`), by overthinking (authenticating when already authenticated), and by skipping implicit prerequisite calls.
- Sec 5.6 memory: "some models save as one key (user profile), others split it (major, year, gender). Splitting quickly exhausts key space"; "Models often hallucinate during key retrieval. Because the key-value store requires exact matches, models should first call list keys ... Even worse, many models give up after a single failure, mistakenly concluding that the information is unavailable".
- Blog 16 sec 5.2: "aggressive removal of memory entries, even when memory storage was not constrained".
- Blog 15 sec 6: failure modes avoids tool use, assumes the event "has not happened yet", pastes the whole question as one query, misreads page content. "a few newer models ... still managed to answer a few specific questions correctly, likely because their more recent knowledge cutoff ... We plan to address this limitation by periodically updating our question sets."
- The paper has no dedicated limitations section (`not found`).

## 13. Details that matter for a generator targeting BFCL v4 and tau2

- Multi-turn user turns are scripted, not simulated; all adaptivity comes from the backend state and from the next scripted turn. A generator should therefore produce (state, per-turn user text, per-turn ground-truth call list), not live dialogue.
- Training prompts should mirror BFCL's two renderings: FC tool field vs the universal prompt (App A) with Python-call syntax; and in prompting mode, tool results come back under the `user` role and held-out functions arrive in a user message.
- Turn termination = a step with no decodable call; so a "no-call" assistant message is how clarification/abstention is expressed, and an undecodable response also ends the turn.
- Missing-function entries withhold functions at turn 1, then supply them in a later user turn; the assistant must not call a made-up function.
- Entries are scored all-or-nothing per entry across turns; 20-step cap per turn.
- Single-turn answer formats are strict about types (int vs float in Java/JS, `5.0` required), recursion into lists/dicts, order of lists, and string normalisation (App H).
- Format sensitivity (non-scoring) varies return syntax (python/json/verbose_xml/concise_xml), doc syntax (json/python/xml), `<TOOLCALL>` tags; "Format sensitivity test cases are only supported for prompt (non-FC) models" (leaderboard page).
- Web-search answers must be wrapped as `{'answer': ..., 'context': ...}`; memory entries must go through the memory API with no dialogue history at evaluation time.
- Unresolved count inconsistencies between the paper and blogs are listed in section 14.

## 14. Scoring rules and known weaknesses

### 14.1 Category-by-category scoring, quoted

Single-turn AST (Simple, Multiple, Parallel, Parallel Multiple; also Live AST; Sec 4.1, App H):
- "We restrict the model's output to Python-callable function calls using prompt-based instructions, then extract function names and parameters through Python's ast module. Instead of requiring exact parameter matches, we verify that each parameter belongs to a predefined set of valid values. A function call is correct if the function name matches exactly and if all parameter values fall within their respective possible answers."
- Parallel: "The evaluation follows an all-or-nothing rule: if even a single ground-truth call is unmatched, the entire prediction fails"; "we do not require positional alignment; any predicted call a_i may match any ground-truth call b_j".
- Types: "Python only: an int may be supplied where a float is expected"; "Java & JavaScript: when documentation specifies a float, the model must output a literal float (e.g. 5.0); an int such as 5 is incorrect"; "Supplying a float for an int parameter is invalid in all languages."
- Lists/tuples: "Order matters: [1,2,3] != [2,3,1]. For order-agnostic questions, all permutations of the correct answer are enumerated." Nested types checked recursively.
- Strings: "Comparison is case-insensitive"; "whitespace removed, punctuation ,./-_*^ stripped"; possible answers list e.g. ["20th June", "2023-06-20", "06/20/2023", "Jun.20, 2023"] and ["New York City", "NYC"].
- Dicts: "Key presence and value correctness are checked. Key order is ignored." List of dicts: list order matters.
- Java/JS: code-construct strings "converted to Python equivalents using Tree-Sitters"; types validated (a Java long must end with L).

Single-turn Executable (Sec 4.2): "For functions that output deterministic results, we check for exact-match of the response. For functions whose outputs are time sensitive, we execute the ground truth function call and the model's output function call simultaneously and match the results ... For nested lists or dictionaries, we perform structure matching, which only checks the length of the list and the presence of the dictionary key."

Crowd-sourced Live: "relies solely on the AST matcher" (Sec 4).

Irrelevance / Relevance (hallucination measure; Sec 3.1, App C.2): Irrelevance "Single or multiple available tools, but no function invocation is expected"; Relevance "At least one function call is expected". How a score is computed beyond that is `not found` in the paper; the V3 blog gives the operational definition by implication ("If the model doesn't output any valid function calls in a step, we consider this the end of the current turn ... This method aligns with how we determine if the model makes any function call in the irrelevance category in the single-turn scenario"). Whether Relevance checks parameter values: `not found`.

Multi-turn (Base, Missing Parameters, Missing Functions, Long Context; Sec 4.4, blog 13):
- "For multi-turn tasks, we employ two checks after each turn: state-based and response-based. An entry is correct only if it passes both checks in all turns."
- "State-Based Evaluation compares the system's final state after each turn (i.e., after all function calls) with the ground-truth state. Multiple sequences of function calls can achieve the same result, but the final state must match the labeled outcome."
- Blog: "State-based evaluation focuses on comparing the backend system's state (excluding the private attributes, i.e., the ones that start with _) after all function calls are executed at the end of each turn".
- "Response-Based Evaluation verifies that the model follows the necessary sequence of function calls (the minimal viable execution result path) to produce the requested output. This is critical for read-only requests".
- Blog: "The ground truth is the minimal viable execution result paths labeled with full context of the existing states. The model result is considered correct if it contains the ground truth as a subset, even if it contains additional function calls or takes a different trajectory."
- "force-terminated entries will be marked wrong, even if they happen to pass the checks" (20-step cap).
- Missing Parameters / Missing Functions: no separate scorer is described. Because the ground truth for the affected turn is empty (tau_i = empty, App D.2), a model that calls anything there changes state or adds calls; the exact comparison for an empty-trajectory turn is `not found` (inference only, unverified: both checks then reward making no state-changing call on that turn, and later turns still need the correct calls once the information or function arrives).

Agentic Web Search (Sec 4.5, blog 15 sec 5): "Our evaluation pipeline uses an exact-match metric focusing specifically on the 'answer' field." "answers undergo normalization that converts text to lowercase and removes punctuation marks (e.g., ,./-\_\*^()) ... An answer is marked correct if the normalized ground-truth phrase exactly matches the provided response." Paper: "A prediction is deemed correct if and only if the normalized strings are identical."

Agentic Memory (blog 16 sec 4): "Responses are evaluated against ground truth to determine correctness" by a "Verifier"; ground truth are lists such as ["Immersive analytics", "Human computer interaction"]. The matching rule (substring? exact? any/all of the list) is `not found` in the blog and in the paper's Sec 4.5 text, which only describes the exact-match answer-field rule for the agentic category as a whole.

SQL (paper Sec 3.4.3): translated from JSON function calls to SQL deterministically; the comparison rule is `not found`. SQL is a Table 1 column but not in the V4 composition tree.

Format sensitivity (blog 17): "BFCL relies on AST ..., or state-transition based verification"; it is listed as Non-Scoring in the V4 composition (5200 entries = 26 configurations x 200).

### 14.2 How the final score is aggregated

- V4 blog (15), "Full Leaderboard Score Composition" and "Scoring Methodology": "Overall Score = (Agentic x 40%) + (Multi-Turn x 30%) + (Live x 10%) + (Non-Live x 10%) + (Hallucination x 10%)". "Percentage Weighted Average: The main categories ... are combined using fixed percentage weights"; "Unweighted Average: Subcategories are averaged equally regardless of test case count (e.g., Agentic combines Web Search and Memory with equal weight)"; "Weighted Average: Subcategories are weighted by their actual test case counts (e.g., Live categories are weighted proportionally by the number of test cases in each subcategory)."
- Entry counts as printed: Overall 5088; Agentic 665 (Web Search 200 = Snippet 100 + No Snippet 100; Memory 465 = Vector Store 155 + Key Value Store 155 + Rec Sum 155); Multi-Turn 800 (Base 200, Missing Function 200, Missing Parameter 200, Long Context 200); Live 1351 (258 + 1053 + 16 + 24); Non-Live 1150; Hallucination 1122 (Non-Live Irrelevance 240 + Live Irrelevance 882); Non-Scoring 5218 (Format Sensitivity 5200 + Live Relevance 18). Check: 665+800+1351+1150+1122 = 5088. The text extraction flattened the tree, so the parent of each count was inferred from order and from this arithmetic.
- Stated differences between sources: (a) The paper's Table 1 "Overall Acc" column has no stated formula (`not found`); recomputing the unweighted mean of the 21 sub-columns for gpt-4o (Prompt) gives 73.5, not the printed 66.4, so it is neither that mean nor derivable from the text. (b) The V3 blog lists Overall as "Unweighted Average (4441)" and says "This leaderboard composition is now outdated." (c) The live leaderboard page header (updated 2026-04-12) still says "Overall Accuracy is the unweighted average of all the sub-categories" while pointing to the blog for composition; I could not check the rendered table, so which rule the page applies is unverified. (d) The paper puts SQL under Agentic (Table 1); the V4 tree has Agentic = Web Search + Memory only. (e) Multi-turn is "1000 queries" in Sec 1, 800 in Fig 4 and the V4 tree (Composite dropped). (f) Crowd-sourced "more than 67,000" (Sec 1) vs 64,517 (App E.2).

### 14.3 Known weaknesses

Stated by the authors:
- State checks cannot see read-only calls: "it cannot detect whether non-state-changing functions (e.g., get_zipcode_by_city or estimate_distance) were actually invoked", hence the second check.
- Pure response matching was dropped because of "Inconsistent Trajectories", "Error Recovery Scenarios", and "Handling Redundant Actions" (blog 13), replaced by subset matching.
- Single-turn set is public and can leak: Sec 5.5 contamination analysis; xLAM-7B flagged.
- Web search: parametric knowledge still answers some questions; fixed question set needs periodic refresh; models can answer from snippets without fetching; retrieval via live DuckDuckGo changes over time (the authors respond with "recent but stable" questions).
- Memory results are a mixture of backends and prompts; no scoring formula is published in the blog ("verifier").
- FC vs prompt mode are scored on the same leaderboard although "Format sensitivity test cases are only supported for prompt (non-FC) models".

Observations from my reading (not authors' claims):
- Because multi-turn user turns are scripted and ground truth is one human-labelled minimal path, an entry can only be solved if the dialogue stays on the scripted path; clarifying questions on Base turns end the turn with no call.
- AST matching checks parameter values against enumerated lists; coverage of valid paraphrases depends on the possible-answer lists (case/punctuation normalisation only).
- Overall weights give Agentic 40 percent and Multi-Turn 30 percent, so Memory (465 entries, near-zero for most models) and Web Search (200) dominate the headline number although Live plus Non-Live together are 20 percent.
