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
# GRPOTrainer rejects nn.DataParallel when a single process sees two GPUs.
export CUDA_VISIBLE_DEVICES=0

echo "PHASE_E_GEMMA_RESTART_START $(date)" >> "$LOG"
run() {
  echo "===== $(date) $* =====" >> "$LOG"
  "$PY" -u scripts/phase_e_crossfamily_neurons.py "$ROOT" "$@" >> "$LOG" 2>&1
  echo "RC $? :: $* :: $(date)" >> "$LOG"
}

for mode in boxed_only boxed_guarded gt; do
  run train gemma_it "$mode"
  run eval "$ROOT/ckpts/gemma_it_$mode" "gemma_it_$mode" gemma_it
done
run neurons-family gemma_it

run family gemma

echo "PHASE_E_GEMMA_RESTART_DONE $(date)" >> "$LOG"
