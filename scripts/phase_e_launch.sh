#!/bin/bash
set -u
ROOT=/scratch/cse/dual/cs5221139/col864_project
PY=/scratch/cse/dual/cs5221139/envs/col864/bin/python
LOG=$ROOT/results/phase_e.log
mkdir -p "$ROOT/results" "$ROOT/ckpts"
cd "$ROOT"
export HF_HOME=/scratch/cse/dual/cs5221139/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "PHASE_E_LAUNCH $(date)" >> "$LOG"
run() {
  echo "===== $(date) $* =====" >> "$LOG"
  "$PY" -u scripts/phase_e_crossfamily_neurons.py "$ROOT" "$@" >> "$LOG" 2>&1
  echo "RC $? :: $* :: $(date)" >> "$LOG"
}
run neurons-existing
run eval Qwen/Qwen2.5-Math-1.5B qwen_base qwen
run train qwen boxed_only
run eval "$ROOT/ckpts/qwen_boxed_only" qwen_boxed_only qwen
run train qwen boxed_nocode
run eval "$ROOT/ckpts/qwen_boxed_nocode" qwen_boxed_nocode qwen
run eval "$ROOT/grpo_edge_v2" qwen_edge_gold qwen
run intervene transplant 1024
run intervene knockout 1024
run intervene random 1024
run intervene yan_l18_20 1024
run family llama
run family gemma
run train qwen boxed_only
run eval "$ROOT/ckpts/qwen_boxed_only" qwen_boxed_only qwen
run train qwen boxed_nocode
run eval "$ROOT/ckpts/qwen_boxed_nocode" qwen_boxed_nocode qwen
run neurons-qwen-all
echo "PHASE_E_LAUNCH_DONE $(date)" >> "$LOG"
