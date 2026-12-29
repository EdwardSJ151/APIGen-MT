#!/bin/bash
# User 2026-12-29: BFCL v4 web search (100 + 100 entries) here, for the three final models whose full BFCL v4 without web search was scored on the
# cluster (its search returned junk): the v2 DFT warm-ups of 4B and 9B (final_4b_dftv2_s300, final_9b_dftv2_s300) and 9B GRPO seed 313 (final_seeds9b).
# The same harness as base 4B, base 9B and L3x (gpu_fill.sh, score()): eval_bfcl_subset.sh, online fp8, thinking off, the shared search cache
# bfcl/web_full/search_cache.sqlite, one search a second per run. GPU 1 (4060): the 4B model; GPU 0 (3090): the two 9B models, one after the other.
W=/home/pressprexx/Code/CEMIG_NLP/APIGen-MT/runs/v1/local_kl; A=/home/pressprexx/Code/CEMIG_NLP/APIGen-MT; M=/home/pressprexx/Code/CEMIG_NLP/multistep-tool
PY=$M/.venv-rl/bin/python; B=$W/bfcl/web_full; WEB=web_search_base,web_search_no_snippet; REPO=EdwardSJ151/cemig-final-models
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $W/web_final3.out; }
set -a; source $M/.env 2> /dev/null; set +a
one() {  # one TAG SIZE HUB_FOLDER GPU PORT
  local tag=$1 size=$2 sub=$3 gpu=$4 port=$5 merged=$W/merged_$1
  log "$tag: download $sub"
  $PY -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], allow_patterns=[sys.argv[2] + '/*'], local_dir=sys.argv[3])" \
    $REPO $sub $W/hub > $W/download_$tag.out 2>&1 || { log "$tag: download FAILED (see download_$tag.out)"; return 1; }
  log "$tag: base $($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['base_model_name_or_path'])" $W/hub/$sub/adapter_config.json)"
  [ -f $merged/config.json ] || CUDA_VISIBLE_DEVICES="" HF_HOME=$M/.hf_cache $PY $A/src/v1_train.py merge --adapter $W/hub/$sub --out $merged \
    --size $size > $W/merge_$tag.out 2>&1 || { log "$tag: merge FAILED (see merge_$tag.out)"; return 1; }
  log "start $tag on GPU $gpu"
  (cd $M && KEEP=web_search CATEGORIES=$WEB MODEL=$merged TAG=$tag GPU=$gpu PORT=$port BFCL_ROOT=$B BFCL_SEARCH_CACHE=$B/search_cache.sqlite BFCL_SEARCH_GAP=1.0 \
     SUBSET_SCRIPT=../../../../APIGen-MT/scripts/local_train/subset_ids_mt.py SCORES_SCRIPT=subset_scores_v2.py THREADS=16 SEQS=16 \
     bash scripts/eval_bfcl_subset.sh > $W/eval_$tag.out 2>&1) || log "$tag FAILED (see eval_$tag.out)"
  log "done $tag: $(python3 -c "import json;d=json.load(open('$B/$tag/scores_v2.json'));print({k:f\"{v['right']}/{v['of']}\" for k,v in d['categories'].items()})" 2>&1 | tail -1)"
  log "$tag search failures: $(python3 $A/scripts/local_train/search_fail_scan.py $B/$tag 2>&1 | tail -3 | tr '\n' ' ')"
  rm -rf $merged
}
# merge online: the local snapshot of Qwen3.5-9B lacks its README, LICENSE and .gitattributes, and an offline snapshot_download refuses it
[ "${1:-all}" = 9b ] || ( one dft4b_v2_web 4B final_4b_dftv2_s300/dft/adapter 1 8001 ) &
[ "${1:-all}" = 4b ] || ( one dft9b_v2_web 9B final_9b_dftv2_s300/dft/adapter 0 8000; one grpo9b_s313_web 9B final_seeds9b/grpo_L3_9b_s313/adapter 0 8000 ) &
wait
log "web_final3 done"
