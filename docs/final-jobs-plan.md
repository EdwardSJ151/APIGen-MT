# Final-model jobs (cluster, 2026-12-27)

Six one-card jobs (multistep-tool `sauron/final_*.yaml`, queue `sauron/final_queue.py`, script `sauron/final_run.sh`), submitted in this order;
the cluster starts them in that order, three at a time:

| # | File | Job | Steps |
|---|---|---|---|
| 1 | final_4b_s300 | sft_grpo, 4B, seed 300 | DFT LoRA warm-up, scored alone; GRPO from it on L3_4b, scored at step 150 |
| 2 | final_grpo9b_s300 | grpo, 9B, seed 300 | GRPO from base 9B on L3_4b, then on L3_9b, each scored at step 150 |
| 3 | final_grpo9b_s301 | grpo, 9B, seed 301 | the same, seed 301 |
| 4 | final_4b_s301 | sft_grpo, 4B, seed 301 | the same as 1, seed 301 |
| 5 | final_9b_s300 | sft_grpo, 9B, seed 300 | DFT LoRA warm-up, scored alone; GRPO from it on the prompt set that did better in jobs 2-3 (PROMPTS=auto; L3_9b if neither finished) |
| 6 | final_9b_s301 | sft_grpo, 9B, seed 301 | the same as 5, seed 301 |

- **DFT warm-up:** the warm-up of the 48 h GRPO job (the best SFT so far, sd_filtered: 52.1 on the BFCL subset): LoRA rank 16, 1 epoch, LR 1e-5,
  grad accumulation 8, DFT objective, on the 5,000 rows of `sft/rows.jsonl` named in `sft/dft_row_ids.txt` (seed 0, the v2-nomw SFT rows without the conversations of
  either prompt set; ids only, the rows are in the bundle already). Loss normalised per supervised token (`--loss-norm token`, the default since 2026-12-25). Row length: the longest that passes a
  two-step memory probe, from 131,072 tokens down.
- **GRPO:** the local L3 recipe (`scripts/local_train/local_queue2.sh`): 150 steps, 8 answers per prompt, 8 rows per step, LR 2e-5, LoRA rank 32,
  strict text reward, 1,024 answer tokens, 12,288-token rows, solved prompts retired; checkpoints every 25 steps with the optimizer kept, and a
  killed run resumes from its last checkpoint.
- **Prompt sets** (`prompts/` of the bundle): L3_4b = L3's 1,692 prompts (4B-filtered single-reply slices plus recovery slices at most 3/7 of
  them); L3_9b = the same 4,000 + 741 candidates filtered with base 9B (`scripts/local_train/local_queue10.sh`), the same rule.
- **Scoring:** full BFCL v4 without web search (every entry of the other 20 categories, instruct mode, bf16), resumed from the answers already
  written (`ALLOW_OVERWRITE=0`). Web search (200 entries) runs on the local machine with its search cache, which completes the official overall.
  `overall_without_web` (BFCL's weights without the web half of agentic: non-live 10, live 10, irrelevance 10, multi-turn 30, memory 20) is what
  PROMPTS=auto compares. Held-out envs and tau2 come after all jobs.
- **Outputs:** `outputs/<file name>/` per job (results.json, RESULTS.md, dft/, runs/<run>/ckpt/, bfcl/<tag>/); run folders carry the prompt
  set and seed, so nothing is overwritten. Each scored model's adapter and BFCL folder go to the public model repo `EdwardSJ151/cemig-final-models` (the private quota is too small)
  under `<job>/<run>/` (a failed upload is logged; the files stay on the cluster).
- **Data:** the bundle tag `v2-nomw-final-2026-12-27` of `EdwardSJ151/cemig-tooluse-v1-train` = v2-nomw-2026-12-25 plus the two prompt sets and the DFT row ids
  (`scripts/final_bundle.py`).
