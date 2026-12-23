# 48 h training job on 2x H100: plan (2026-12-22, for the user to read before anything is built)

Goal: find the training recipe that gives the best BFCL v4 score for Qwen3.5-4B on the current dataset, with every result reproducible.
Built 2026-12-22 (not yet run): `sauron/train_48h.yaml` -> `sauron/train_run.sh` -> `sauron/train_queue.py` in the env repo; changes to the plan below are
marked **(changed)**.

## 1. The dataset and the Hugging Face upload

**What goes up:** the current cleaned dataset, not the output of the house-cleaning job (that job has not run).
- `episodes/`: the cleaned episodes as they are now, one JSONL per (source, arm, env): multi-turn c2 + c3 + c4 (6,341: A 2,114, B 2,148,
  C 2,079) and the shared families (1,777: single-turn 791, abstention 427, memory 299, web search 260). About 750 MB.
- `splits/`: the GRPO splits, rebuilt before the upload (step 2 below): `train.jsonl`, `val.jsonl`, `heldout.jsonl` of blueprints.
- `slices/`: the single-reply prompts of the train split, rebuilt with the new length limit (step 2).
- `sft/`: the natural SFT rows (whole episodes, every assistant message supervised) of the train split.
- `MANIFEST.json`: counts per file, the commit of both repos the files were built from, the cleaning log pointers (decision-log M.1-M.12),
  and a hash of every file. The job checks the hashes after the download and refuses to start on a mismatch.
- `README.md`: what each file is, the arms, the held-out envs, licence notes as already recorded for the env data.

**Where:** a new private dataset repo under your Hugging Face account; I'd call it `cemig-tooluse-v1-train` (you choose the name). Token: `HF_TOKEN`
from `.env` (never printed). One upload, then a tagged revision (`v1-2026-12-22`), and the job downloads **that tag**, so a later upload cannot
change what a finished run trained on. About 1.5-2.5 GB in total (the SFT rows are the largest part).

**Before the upload, a secret scan** of every file with the provider patterns we used for the env uploads (API keys, tokens), as the memory rule
for scraped data requires. Episodes contain env fixture values (fake keys such as `wk_live_4f9a1c7d2e` in Airflow variables): the scan reports
them and I check each one is a fixture value, not a real credential.

## 2. Data rebuilt before the upload (CPU only, this machine)

1. **GRPO pool and split with the new bundle:** the current split (4,843 train) predates the cluster4 episodes. Add the 743 cluster4 blueprints
   that pass the full-reward replay. StackExchange (46) needs its env data downloaded again first (it was deleted here to stay above the disk
   floor; about the size of the earlier download, checked before fetching). Same split rule: hash of the blueprint id, 5% validation per train
   env, held-out envs `n122_sms77`, `a016_duffel`, `a003_smartcar` unchanged, so all old scores stay comparable.
2. **Mem0 out of GRPO:** every Mem0 blueprint and slice is removed from the GRPO files (they stay in the SFT rows: Mem0 is for SFT only).
3. **Slices with a longer limit:** the old limit (36,000 characters, about 9,500 tokens) dropped 29,378 of 46,327 single-reply prompts (63%).
   New limit **32,768 tokens** for a slice (prompt + answer). The exact share it keeps is being counted now; the plan assumes most of the 63%.
4. **(changed) SFT rows** at **131,072 tokens** (half the window; keeps about 99.7% of the rows; was 65,536) (the DFT warm-up used 10,240 locally, which kept 1,926 of 5,200 sampled rows).

## 3. Software on the cluster (not this machine)

The job installs into its own venv on the cluster node (nothing on this machine; no disk needed here):
- torch, transformers (the version we train with now), TRL (the AsyncGRPO version we use), PEFT, vLLM (pinned, as in the generation job).
- **(changed)** The Liger kernel is not used: TRL's AsyncGRPO refuses it (`use_liger_kernel` not supported). `sauron/kernel_check.py` reports which
  fast paths transformers picked (gated delta rule: fla; convolution: causal-conv1d or the PyTorch fallback); the job stops if causal-conv1d is
  not usable unless `REQUIRE_CONV=0`.
- **`causal-conv1d`**: without it Qwen3.5's linear-attention layers fall back to a slow PyTorch convolution. **flash-linear-attention** (already
  used). **Liger kernel** (`use_liger_kernel=True` in TRL; its fused loss is not combined with options it conflicts with).
- **A startup check** that fails the job if a kernel is not actually used: it loads the 4B, runs one forward pass and checks the fast paths are
  taken (no fallback warning, `causal_conv1d` imported by the model code), and prints the versions.
- vLLM for the rollouts: prefix caching on (the 16 answers to one prompt share it), chunked prefill, fp8 KV cache, larger `max-num-seqs` and
  `max-num-batched-tokens` than the defaults.
- SearXNG, set up as in the baseline job, for the web-search part of the BFCL scoring.

## 4. Training settings shared by every run

- **Seeds:** training seeds **300 and 301** (and **302** for the third seed of the best run type). Fixed in the job, written into every result.
  The BFCL scoring seed stays fixed (one seed per checkpoint, the same for every run).
- **Batch:** 32 prompts per step, 16 rollouts per prompt (512 answers per step). If the measured step time makes the list below not fit,
  16 x 16 is the fallback, decided by the timing run, not by guess.
- **Steps:** 100; checkpoints saved at **25, 50, 75, 100**. Steps 50 and 100 are scored; 25 and 75 are kept (scorable later).
- **Filter (for the filtered runs):** before training, the run's starting model answers each training prompt 8 times; prompts it always gets
  right or always gets wrong are left out (prompts always wrong but with partial credit are kept, as in S-GRPO 2). During training, a prompt that
  all 16 rollouts solve is removed for good (FireFly). If a filter pass over every prompt is too slow, it runs on a random part of them
  sized from the timing run, and the summary says how many were filtered.
- **Reward:** the stricter text-reply reward (`v1_rl.text_reward`) on every filtered run, since filtering without it taught the model to ask for
  confirmation (S-GRPO 2).
- **LoRA** r32 at lr 2e-5 (as now), except the full fine-tuning run (lr 1e-6, as the published 4B recipes).
- **Length limits:** 32,768 tokens for single-reply GRPO, 65,536 for SFT and whole-conversation GRPO; answers up to 1,024 tokens (single reply),
  as now.

## 5. Runs, most important first

| # | run | what it tests |
|---|---|---|
| 1 | **sd, filtered**, seed 300: DFT warm-up on the cleaned SFT rows, then filtered single-reply GRPO with the stricter reward | our best result so far (40.1), now with the filter, more data and 100 steps |
| 2 | **filtered S-GRPO 3**, seed 300: the same GRPO from the base model | how much of run 1 is the warm-up |
| 3 | **S-GRPO 1**, seed 300: unfiltered, old reward | the reference all other runs are compared with |
| 4 | **seed 301 of runs 1 and 2** | whether the winner holds on a second seed |
| 5 | **whole conversations**, seed 300, starting from the best single-reply checkpoint, filtered episodes, loop penalty (repeated identical calls, calls well past the reference count) | whole-conversation GRPO after single decisions are learned |
| - | **(changed) Fission-GRPO dropped**: our single-reply reward compares calls with the reference and never runs them, so there is no env error to build a recovery prompt from | - |
| 6 | **Fission-GRPO**, seed 300, on the best single-reply setup: failed rollouts plus the env's error become recovery prompts | learning to recover from errors |
| 7 | **full fine-tuning** of the best setup, seed 300 | LoRA vs the published recipes' full fine-tuning |
| 8 | **RFT warm-up**, seed 300: the base model plays training blueprints, its own successes are the SFT data, then the GRPO of run 1 | the model's own data vs DeepSeek's as warm-up |
| 9 | **seed 302** of the best run type | third seed for the paper |

"Best" in 5-7 and 9 means the best of the runs before it, picked by the rule in section 7. Runs that do not fit in the 48 h are reported as not
run. Runs 5, 6 and 8 need new code (episode filter and loop penalty, Fission prompts, RFT generation); 1-4, 7 and 9 reuse what exists.

## 6. Schedule (no idle GPU)

1. Setup, kernel check, data download and hash check.
2. **Timing run:** 3 steps of run 1's GRPO and a short scoring, to measure step time and scoring time on the H100s. The summary records both, and
   the job decides from them whether the list runs at 32 x 16 or falls back.
3. For each run in order: **train on both GPUs** (one writes rollouts with vLLM, one trains); when training ends, **score step 50 on GPU 0 and
   step 100 on GPU 1 at the same time**; when both finish, the next run starts. SFT warm-ups (runs 1, 8) train on one GPU; the other GPU uses
   that time to score the previous run's checkpoint 75 when its 50 and 100 disagree.
4. A resubmit continues from the last finished item.

## 7. Scoring

**New BFCL v4 subset**, covering every scored part:

| part | entries |
|---|---|
| multi-turn (base, miss_func, miss_param, long context) | 400: 100 each, including the old 170 |
| web search | all 100 questions, with and without snippets |
| memory (kv, vector, recursive summary) | 50 per backend |
| single calls (non-live and live) | 100 |
| irrelevance and relevance | 100 |

The ids are drawn once with a fixed seed and stored in the job, so every run sees the same entries. Each scored checkpoint reports:
- the new subset per category and its total weighted with BFCL's own weights (non-live 10, live 10, irrelevance 10, multi-turn 30, agentic 40),
  labelled as a subset estimate, not the official score;
- **the old 170-entry subset numbers**, comparable with every result so far (taken from the same scoring, since the 170 are inside the 400);
- our validation and held-out-env play (as now, 160,000-character context).

**Picking the best checkpoint of a run:** the new subset's weighted total, ties broken by the held-out envs; never our own validation alone.

## 8. Outputs

`outputs/train_48h/<run>/`: settings (JSON, with seed, data revision and commits), training log, checkpoints 25/50/75/100 (LoRA adapters; the
full fine-tuning run keeps only 50 and 100 to save space), scores. `outputs/train_48h/RESULTS.md`: one table of every run and checkpoint, new
subset and old subset side by side, and the timing measured. Adapters of the best runs can go to the same Hugging Face account afterwards (private).

## 9. Later, only after every run above is done (user, 2026-12-22)

- More steps (150-200) for the best setup, and a second round (re-filter the prompts with the trained model, train on the fresh set, as
  Grafting does). Not a priority.
- Use per run: about 3,200 single-reply prompts of an estimated 13,000 useful ones after the filter (about 40,000 fit the new limit); whole
  conversations: the filter keeps part of the ~5,500 train conversations, and 100 steps x 32 may use all of them, some twice; SFT warm-up: a
  sample of about 5,000 of the ~21,000 SFT rows. Exact numbers from the length count and the filter pass.

## 9. Open points for you

- The dataset repo name.
- Whether runs 5, 6 and 8 should be built now (more code, more risk before the job) or the job should start with 1-4, 7 and 9 and the other
  three be added for a second job.
- Whether to re-fetch the StackExchange data here (46 blueprints) or upload without them.

## 10. (changed) Details settled while building

- S-GRPO 1 runs with its exact original reward (`--text-reward original`, recovered from the session log; rl-sft-research.md 2026-12-22 23:35).
- The filter samples each starting model once (K = 8 answers stored per prompt, `pass_rates.jsonl`) and is shared by the runs with that starting
  model; the kept prompts are written per text reward (`slices_<reward>.jsonl`) from the stored answers, without sampling again.
- Batch: 16 rollouts per prompt; rows per optimizer step = ceil(32 x 16 / measured samples per row), from a 3-step timing run. TRL counts a prompt
  shared by its 16 rollouts once, so a step costs far less than 512 full sequences.
- Scoring: `src/eval/bfcl/subset_ids_v2.py` (986 entries: 400 multi-turn incl. the old 170, 200 web search, 150 memory questions + 36 prerequisite
  entries, 100 single calls, 100 irrelevance/relevance) and `subset_scores_v2.py` (checked: it reproduces sd's old 43.8 from sd's old run).
- Whole-conversation filter and RFT data: `APIGen-MT/scripts/play_pool.py` (frontier / rft).
