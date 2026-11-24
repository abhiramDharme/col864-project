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

while pgrep -f "/scripts/phase_e_followup.sh" >/dev/null 2>&1; do
  sleep 30
done

echo "PHASE_E_GEMMA_FINISH_START $(date)" >> "$LOG"
"$PY" -u scripts/phase_e_crossfamily_neurons.py "$ROOT" family gemma >> "$LOG" 2>&1
echo "RC $? :: family gemma :: $(date)" >> "$LOG"
echo "PHASE_E_GEMMA_FINISH_DONE $(date)" >> "$LOG"
