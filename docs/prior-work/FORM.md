# Reading form for prior-work notes (one file per paper)

Read the WHOLE paper, appendices, tables, figure captions and footnotes included. Write notes to `docs/prior-work/<key>.md` in this folder. Facts only, each with its section, table or appendix reference and, for any number or claim that matters, a short verbatim quote. Mark anything not found as `not found` and anything you could not verify as `unverified`. Never fill a gap from memory.

Sections of the notes:
1. Source: exact title, venue, version read, URL, whether the full text was read (say if a part was truncated or unreadable).
2. Goal and claims: what the paper says it contributes, in its words.
3. Pipeline, step by step: every stage from raw source to training example, with the models used at each stage, prompts' purpose, counts at each filter (how many kept or rejected and why).
4. Tools and environments: where tools/APIs come from, how environments or state are built, how many, how tools are grouped or clustered, how state is initialised.
5. Dependencies and ordering: ANY use of tool dependencies, call order, producer/consumer relations, dependency graphs, chains, or preconditions (how found, who found them, how used in generation or reward, any ablation). Say `none` only after checking the whole paper.
6. Task and conversation generation: blueprints, tasks, user simulation, turns, abstention/clarification/missing-information handling, what a final training example looks like.
7. Validation, filtering, deduplication, decontamination, and any overlap analysis with benchmarks.
8. Training recipe: base models, SFT/RL method, hyperparameters, data sizes and mixtures, loss masking, how multi-turn data is rendered (full dialogue vs single step), reasoning/thinking handling.
9. Evaluation: benchmarks and versions, protocol, decoding, number of runs, seeds, statistics, held-out handling, baselines (self-trained vs public rows).
10. Ablations: each one with what was varied and the numbers.
11. Results: the main numbers with table references.
12. Limitations the authors state, and failure analyses.
13. Details that look important for someone building a tool-use data generator for BFCL v4 and tau2-bench but fit nowhere above.
