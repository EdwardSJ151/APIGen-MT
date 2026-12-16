# ToolACE: Winning the Points of LLM Function Calling

## 1. Source
- Title: "ToolACE: Winning the Points of LLM Function Calling". Authors: Weiwen Liu, Xu Huang, Xingshan Zeng et al. (Huawei Noah's Ark Lab, SJTU, USTC and others).
- Venue: ICLR 2025 ("Published as a conference paper at ICLR 2025"). arXiv:2409.00920; v1 2 Sep 2024, v2 25 Jul 2025.
- Read: arXiv v2 PDF, 13 pages main + appendices A-H (to page 23), in full. v1 was not read; v1 may differ.
- Release: model and a subset of the data at https://huggingface.co/Team-ACE (not opened).

## 2. Goal and claims
- "ToolACE, an automatic agentic pipeline designed to generate accurate, complex, and diverse tool-learning data, specifically tailored to the capabilities of LLMs."
- Three modules: Tool Self-evolution Synthesis (TSS), Self-Guided Dialog Generation (SDG), Dual-Layer Validation (DLV).
- "a comprehensive API pool of 26,507 diverse APIs" (Abstract); Table 1: 390 domains, supports nested, parallel, dependent and multi-type data.
- "models trained on our synthesized data - even with only 8B parameters - achieve state-of-the-art performance, comparable to the latest GPT-4 models."

## 3. Pipeline, step by step
1. TSS (2.1): (a) Speciation: from API-related pretraining documents (manuals, API docs, specs, tutorials) a frontier LLM extracts an API domain and functionalities, recursively building a hierarchical API context tree. (b) Adaptation: sample a subtree per API so each API has distinct functionalities (some cover many nodes, some one). (c) Evolution: an LLM synthesizes new APIs from a sampled subtree plus an API example from a buffer, applying diversity indicators (add functionality/parameters, add constraints, mutate parameter type, update returned results). Output APIs have nested types (lists of lists, lists of dicts).
2. SDG (2.2): sample one or more APIs from the pool; three LLM agents (user, assistant, tool) role-play. Four dialog types: single, parallel, dependent, non-tool-use. Assistant action space: call APIs, request further information, summarize tool feedback, give non-tool answer. "each assistant action is generated multiple times, and only responses with consistent decisions across multiple instances are adopted." A structured "thinking" process is used for tool-call decisions. The tool agent simulates outputs (no real execution). Dialogs run "until the target turn length is reached".
3. Complexity evaluation (2.2.2, 2.2.3): the model to be tuned computes mean token loss H_M(x, y) (Eq. 1) on a sample; samples too easy get a harder follow-up instruction to the user agent (more APIs or larger divergence from API description); too hard, simpler.
4. DLV (2.3): rule layer then model layer, "overseen by human experts" (extent not specified).
- Counts of generated vs kept data per stage: not found. Total dataset size is not stated in the main text; subsets of 60,000 (complexity ablation) and 30,000 (diversity) and 25,000 (data comparison) are mentioned. Models used for each step beyond "a frontier LLM": not found (Appendix F gives only benchmark prompts).

## 4. Tools and environments
- API pool: real and synthesized APIs ("incorporating both real and synthesized APIs", 2.1); 26,507 APIs, 390 domains (Table 1). Real-API sources and the real/synthetic split: not found.
- Clustering: for the diversity ablation, APIs are "clustered into 30 groups based on the API context tree" (3.3.3).
- Environment: none; tool outputs are LLM-simulated; no state.

## 5. Dependencies and ordering
- Dependent function calls are one of the four generated dialog types (2.2.1) and are a column in Table 1 ("Dependent"), but the paper gives no procedure for how dependent API sets are chosen. The only stated mechanism: "One or more API candidates are sampled from our curated API pool and present[ed] to the agents" (2.2.1). No dependency graph, producer/consumer annotation, or precondition modelling: none found.
- Dependency ablation (Appendix E.2, Table 7), data-type replacement at fixed 25,000 samples: w.o. Dependent: overall 57.97 vs 58.19 full; non-live AST 87.63 vs 86.97; multi-turn 15.50 vs 16.50. The authors: "removing nested and dependent samples has a relatively minor effect ... Few test samples require nested arguments, and almost none involve dependent tool usage." So the effect of dependent data is measured only on BFCL-v3 as of 2024.
- Comparison (Table 6, 25k each): ToolLLM data, "primarily multi-step and dependent", reaches 24.90 overall and 0.00 multi-turn on BFCL, "weak generalization".

## 6. Task and conversation generation
- Multi-turn: multi-agent dialogs to a target length. No fixed blueprint; no task-level plan. Complexity steered by loss.
- Missing-information and abstention data are generated as "non-tool-use" / multi-type dialogs: irrelevance (tools cannot solve the task) and missing required parameters, where the assistant asks the user (Appendix D, Figure 12: runAndroidEmulator missing device_name, system_image, api_level; "lacks the required parameters ... Please provide these details"). How these are produced (tool removal, parameter dropping) is not described.
- Final example: tool list + user/assistant turns + calls in a bracketed text format (Appendix F).

## 7. Validation, filtering, dedup, decontamination
- Rule checker (Appendix B, Table 4): JSON-Schema compliance and necessary fields; API name in tool list; required parameters present; formats/patterns match definition; dialog fields, assistant response length, invalid characters, mixed-language, completeness; API names consistent between call and response; role order; tool response follows call.
- Model checker (2.3): decomposed into sub-queries answered by separate LLM experts: hallucination detection (parameter values not in query or system prompt), consistency validation, tool response check; plus prompts to remove repetition and meaningless tokens.
- Ablation of DLV (Fig 3): without any verification, without model check, and final; smaller datasets with more verification. Exact numbers appear only in the bar-chart text (e.g. overall 89.17 vs 90.82 vs ~92.79 visible in the extraction); the mapping of numbers to bars was not verified.
- Deduplication: only "verification prompts to eliminate repetitive responses". Decontamination vs BFCL/API-Bank: not found. No overlap analysis.

## 8. Training recipe
- LLaMA-3.1-8B-Instruct SFT with LoRA, rank 16, alpha 32, all modules; lr 1e-4, warmup 0.1, cosine, batch 48, 3 epochs (Table 5). Also Qwen1.5 series (0.5B-7B) and LLaMA-3-8B. Loss masking, dialog vs step rendering, thinking handling: not found.

## 9. Evaluation
- BFCL-v3 (4,951 cases: 3,951 single-turn, 1,000 multi-turn; leaderboard snapshot 09/20/2024, Table 2) and API-Bank (314 dialogues, 753 calls). Ablations use non-live categories only (footnote 3). General abilities: MMLU, HumanEval, GSM8K, CommonSenseQA. Seeds, number of runs, variance: not found. Baseline rows are leaderboard-copied for public models; xLAM and others are not retrained except in Table 6.

## 10. Ablations
- DLV (Fig 3), complexity (Fig 4: easy/medium/hard 60k each; medium slightly best), diversity (Fig 5: 6/14/30 API clusters, ~30k each; positive correlation, especially irrelevance), model size (Fig 6), backbones (Fig 7).
- Data types (Table 7, 25k): w.o. Parallel overall 50.60 (non-live AST 74.75, multi-turn 1.75); w.o. Dependent 57.97; w.o. Nested 57.19; w.o. Multi-type 42.71 (irrelevance 6.99, multi-turn 1.75, Live AST 47.89); ToolACE 58.19. Replacing multi-type data cost irrelevance detection almost entirely.
- Evaluator (Table 8): self-evaluator LLaMA-8B 59.22 vs Qwen-7B 57.61 and Qwen-14B 57.67.
- Few-shot ICL vs fine-tune (Table 9): 3-shot LLaMA-8B non-live AST 58.81 vs 89.27.

## 11. Results
- Table 2 (BFCL-v3, 09/20/2024): ToolACE-8B overall 59.22 (rank 3); non-live AST 89.27, exec 90.07, live AST 73.21, multi-turn 14.37, relevance 85.37, irrelevance 83.81.
- Table 3 (API-Bank): ToolACE-8B call 75.94, retrieval+call 47.41.
- Table 6 (25k each): ToolACE overall 58.19, multi-turn 16.50, irrelevance 86.42 vs xLAM 40.51 / 4.38 / 11.87 and ToolLLM 24.90 / 0.00 / 4.41.

## 12. Limitations (Appendix H)
- Complexity evaluation cost scales with the trained model's size; non-uniform sampling may leave the model "in its comfort zone"; lags GPT-4 on general ability. Multi-turn accuracy stays low (14.37 on BFCL-v3).

## 13. Other details relevant to a BFCL v4 / tau2 data generator
- Multi-type (irrelevance and missing-parameter) data is the single biggest lever on BFCL irrelevance (6.99 vs 86.42) and also affects multi-turn (1.75 vs 16.50), because multi-turn tests need clarification instead of calls (E.2).
- Few-shot examples with other tools mislead the model into calling the example's tools (Appendix G, Fig 16): a generator should avoid training prompts whose examples share tool names with the active tool list.
- The simulated tool outputs are not verified against real executions; hallucination checks are LLM-based.
- The paper's own account is that dependent data hardly moves BFCL-v3; BFCL v4 and tau2 were not tested here.
