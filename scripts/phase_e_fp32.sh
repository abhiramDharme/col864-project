#!/bin/bash
set -u
ROOT=/scratch/cse/dual/cs5221139/col864_project
PY=/scratch/cse/dual/cs5221139/envs/col864/bin/python
LOG=$ROOT/results/phase_e.log
cd "$ROOT"
export HF_HOME=/scratch/cse/dual/cs5221139/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

echo "PHASE_E_FP32_START $(date)" >> "$LOG"
run() {
  echo "===== $(date) $* =====" >> "$LOG"
  "$PY" -u scripts/phase_e_crossfamily_neurons.py "$ROOT" "$@" >> "$LOG" 2>&1
  echo "RC $? :: $* :: $(date)" >> "$LOG"
}

run train qwen200f boxed_only
run eval "$ROOT/ckpts/qwen200f_boxed_only" qwen200f_boxed_only qwen200f
run train qwen200f boxed_nocode
run eval "$ROOT/ckpts/qwen200f_boxed_nocode" qwen200f_boxed_nocode qwen200f
run neurons-qwen-all qwen200f

echo "PHASE_E_FP32_DONE $(date)" >> "$LOG"
