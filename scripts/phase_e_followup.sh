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

echo "PHASE_E_FOLLOWUP_QUEUED $(date)" >> "$LOG"
while pgrep -f "/scripts/phase_e_resume.sh" >/dev/null 2>&1 || pgrep -f "phase_e_crossfamily_neurons.py" >/dev/null 2>&1; do
  sleep 30
done

echo "PHASE_E_FOLLOWUP_START $(date)" >> "$LOG"
run() {
  echo "===== $(date) $* =====" >> "$LOG"
  "$PY" -u scripts/phase_e_crossfamily_neurons.py "$ROOT" "$@" >> "$LOG" 2>&1
  echo "RC $? :: $* :: $(date)" >> "$LOG"
}

run train qwen200 boxed_only
run eval "$ROOT/ckpts/qwen200_boxed_only" qwen200_boxed_only qwen200
run train qwen200 boxed_nocode
run eval "$ROOT/ckpts/qwen200_boxed_nocode" qwen200_boxed_nocode qwen200
run neurons-qwen-all qwen200

run train gemma_it boxed_only
run eval "$ROOT/ckpts/gemma_it_boxed_only" gemma_it_boxed_only gemma_it
run train gemma_it boxed_guarded
run eval "$ROOT/ckpts/gemma_it_boxed_guarded" gemma_it_boxed_guarded gemma_it
run train gemma_it gt
run eval "$ROOT/ckpts/gemma_it_gt" gemma_it_gt gemma_it
run neurons-family gemma_it

echo "PHASE_E_FOLLOWUP_DONE $(date)" >> "$LOG"
