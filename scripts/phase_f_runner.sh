#!/bin/bash
set -u
ROOT=/scratch/cse/dual/cs5221139/col864_project
PY=/scratch/cse/dual/cs5221139/envs/col864/bin/python
LOG=$ROOT/results/phase_f.log
mkdir -p "$ROOT/results" "$ROOT/ckpts"
cd "$ROOT"

export HF_HOME=/scratch/cse/dual/cs5221139/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

echo "PHASE_F_RUNNER_START $(date) host=$(hostname)" >> "$LOG"
run() {
  echo "===== $(date) $* =====" >> "$LOG"
  "$PY" -u scripts/phase_f_research.py "$ROOT" "$@" >> "$LOG" 2>&1
  echo "RC $? :: $* :: $(date)" >> "$LOG"
}
run_mi() {
  echo "===== $(date) MECHINTERP $* =====" >> "$LOG"
  "$PY" -u scripts/phase_f_mechinterp.py "$@" >> "$LOG" 2>&1
  echo "RC $? :: MECHINTERP $* :: $(date)" >> "$LOG"
}

# --- PART 0: Full Mechanistic Interpretability Suite on Existing Valid Qwen Checkpoints (~35 min) ---
run_mi qwen-core "$ROOT"

# --- PART 1: Qwen2.5-Math-1.5B fp32 Causal Deconfounding (200 steps, len=1024) ---
run train qwen200f boxed_codeneutral
run eval "$ROOT/ckpts/qwen200f_boxed_codeneutral" qwen200f_boxed_codeneutral qwen200f math500
run_mi qwen-arm "$ROOT" "$ROOT/ckpts/qwen200f_boxed_codeneutral" qwen200f_boxed_codeneutral

run train qwen200f code_only
run eval "$ROOT/ckpts/qwen200f_code_only" qwen200f_code_only qwen200f math500
run_mi qwen-arm "$ROOT" "$ROOT/ckpts/qwen200f_code_only" qwen200f_code_only

run eval "Qwen/Qwen2.5-Math-1.5B" qwen_base_prompt_nl qwen200f_nl math500
run train qwen200f_nl boxed_only
run eval "$ROOT/ckpts/qwen200f_nl_boxed_only" qwen200f_nl_boxed_only qwen200f_nl math500

run train qwen200f noloop_eos
run eval "$ROOT/ckpts/qwen200f_noloop_eos" qwen200f_noloop_eos qwen200f math500
run_mi qwen-arm "$ROOT" "$ROOT/ckpts/qwen200f_noloop_eos" qwen200f_noloop_eos

# --- PART 2: OOD Generalization on MATH-Perturb Simple & Hard ---
for ds in simple hard; do
  run eval "Qwen/Qwen2.5-Math-1.5B" qwen_base qwen200f "$ds"
  run eval "$ROOT/grpo_edge_v2" qwen_edge_gold qwen200f "$ds"
  run eval "$ROOT/ckpts/qwen200f_boxed_only" qwen200f_boxed_only qwen200f "$ds"
  run eval "$ROOT/ckpts/qwen200f_boxed_nocode" qwen200f_boxed_nocode qwen200f "$ds"
  run eval "$ROOT/ckpts/qwen200f_boxed_codeneutral" qwen200f_boxed_codeneutral qwen200f "$ds"
  run eval "$ROOT/ckpts/qwen200f_code_only" qwen200f_code_only qwen200f "$ds"
  run eval "$ROOT/ckpts/qwen200f_nl_boxed_only" qwen200f_nl_boxed_only qwen200f_nl "$ds"
  run eval "$ROOT/ckpts/qwen200f_noloop_eos" qwen200f_noloop_eos qwen200f "$ds"
done

# --- PART 3: Cross-Family Clean fp32-LoRA GRPO ---
# 3a. Gemma-4-E2B-it (Regime 2: pure extraction unmasking, 0% code, 0% loops)
run eval "google/gemma-4-E2B-it" gemma_it_base gemma_it_lora math500
run train gemma_it_lora boxed_only
run eval "$ROOT/ckpts/gemma_it_lora_boxed_only" gemma_it_lora_boxed_only gemma_it_lora math500
run train gemma_it_lora gt
run eval "$ROOT/ckpts/gemma_it_lora_gt" gemma_it_lora_gt gemma_it_lora math500

# 3b. Llama-3.2-3B-Instruct (Regime 3: competence-limited, clean formatting)
run eval "unsloth/Llama-3.2-3B-Instruct" llama_it_base llama_it_lora math500
run train llama_it_lora boxed_only
run eval "$ROOT/ckpts/llama_it_lora_boxed_only" llama_it_lora_boxed_only llama_it_lora math500
run train llama_it_lora gt
run eval "$ROOT/ckpts/llama_it_lora_gt" llama_it_lora_gt llama_it_lora math500

# --- PART 4: Cross-Family Circuit Comparison + Grafts + Clean Llama-3.2-3B Base Verification ---
run_mi gemma-it "$ROOT" "$ROOT/ckpts/gemma_it_lora_boxed_only" gemma_it_lora_boxed_only
run graft "$ROOT/ckpts/qwen200f_boxed_codeneutral" qwen200f_boxed_codeneutral qwen200f
run graft "$ROOT/ckpts/gemma_it_lora_boxed_only" gemma_it_lora_boxed_only gemma_it_lora

run train llama_base_lora boxed_only
run eval "$ROOT/ckpts/llama_base_lora_boxed_only" llama_base_lora_boxed_only llama_base_lora math500
run train llama_base_lora gt
run eval "$ROOT/ckpts/llama_base_lora_gt" llama_base_lora_gt llama_base_lora math500

echo "PHASE_F_RUNNER_DONE $(date)" >> "$LOG"
