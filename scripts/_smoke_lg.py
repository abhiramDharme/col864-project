import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

ds = Dataset.from_list([{"prompt": "Problem: What is 2+3?\nSolution:\n"}] * 8)
p2 = "/scratch/cse/dual/cs5221139/hf_cache/hub/models--google--gemma-4-E2B/snapshots/433813a669639fd7eaa83155828e9000ed357d53"
tok2 = AutoTokenizer.from_pretrained(p2)
if tok2.pad_token_id is None:
    tok2.pad_token = tok2.eos_token
m2 = AutoModelForCausalLM.from_pretrained(p2, dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True)
for name in ("vision_tower", "audio_tower"):
    for par in getattr(m2.model, name).parameters():
        par.requires_grad = False
for par in m2.model.language_model.embed_tokens_per_layer.parameters():
    par.requires_grad = False
cfg2 = GRPOConfig(
    output_dir="/tmp/smoke_gemma",
    max_steps=1,
    num_generations=8,
    max_completion_length=512,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    bf16=True,
    use_vllm=False,
    report_to="none",
)
tr2 = GRPOTrainer(model=m2, reward_funcs=lambda completions, **kw: [1.0] * len(completions), args=cfg2, train_dataset=ds, processing_class=tok2)
tr2.train()
print("GEMMA_SMOKE_OK peak_gib=", round(torch.cuda.max_memory_allocated() / (1024**3), 2), flush=True)
