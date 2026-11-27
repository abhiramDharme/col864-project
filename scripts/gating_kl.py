"""Step 3 of tracker Section 6.15: is the RL update gated by the prompt format?
Pre-registration: results/prereg_gating_recipe.md.

For each (trained, Base) pair, teacher-force identical token sequences through both models and measure
  K  = mean over response tokens of full-vocab KL(trained || Base)
  A(l) = ||h_trained - h_Base|| / ||h_Base|| at layer l (mean over response tokens; also last prompt token)
under 5 prompt formats, for two response sources:
  own   = Base's sample 0 under that format (not available for chat-nosys)
  fixed = Base's sample 0 under `ours`, the same text for every format

Usage:
  python scripts/gating_kl.py compute {1p5b|7b}      # GPU; writes results/gating_kl_<size>_raw.json
  python scripts/gating_kl.py analyze                 # CPU; writes results/gating_kl.json
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from col864_eval.prompts import render_prompt  # noqa: E402

R = ROOT / "results"
MAX_RESP = 1024
CHAT_NOSYS = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{problem}\n"
              "Please reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n"
              "<|im_start|>assistant\n")
FORMATS = ["ours", "shaotmpl", "sober", "chat-nosys", "none", "fs4"]
TMPL = {"ours": "qwen-boxed", "shaotmpl": "qwen25-math-cot", "sober": "sober", "none": "none", "fs4": "qwen-fewshot4"}
H7 = Path.home() / ".cache/huggingface/hub"


def stella(reward: str) -> str:
    d = H7 / f"models--stellalisy--rethink_rlvr_reproduce-{reward}-qwen2.5_math_7b-lr5e-7-kl0.00-step150/snapshots"
    return str(next(d.iterdir()))


SIZES = {
    "1p5b": dict(
        base="Qwen/Qwen2.5-Math-1.5B",
        pairs={"edge_v2_s0": ("grpo_edge_v2_s0_pragya", "ours"),
               "edge_v2_s2": ("grpo_edge_v2_s2_pragya", "ours"),
               "coin_s2": ("grpo_edge_random_v2_s2_pragya", "ours"),
               "edge_v2_s17_shaot": ("grpo_edge_v2_s17_shaot_pragya", "shaotmpl"),
               "coin_s17_shaot": ("grpo_edge_random_v2_s17_shaot_pragya", "shaotmpl")},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    # Amendment 1, C4: mixed-template true-reward runs (M2 uses K_ours / K_none)
    "1p5b_mixed": dict(
        base="Qwen/Qwen2.5-Math-1.5B",
        pairs={f"mixed_s{s}": (f"grpo_edge_v2_s{s}_mixed_pragya", "ours") for s in (17, 18, 19, 20)},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    # Amendment 2, R2: the same test with Base and trained models in fp32 (checkpoints are stored in fp32)
    "1p5b_fp32": dict(
        base="Qwen/Qwen2.5-Math-1.5B", dtype="float32",
        pairs={"edge_v2_s0": ("grpo_edge_v2_s0_pragya", "ours"),
               "coin_s2": ("grpo_edge_random_v2_s2_pragya", "ours"),
               "edge_v2_s17_shaot": ("grpo_edge_v2_s17_shaot_pragya", "shaotmpl")},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    # Amendment 4: separate bf16 weight rounding from bf16 arithmetic. Weights rounded to bf16 (the deployed model),
    # forward pass in fp32. Base is stored in bf16, so its fp32 load is already exact.
    "1p5b_bf16w": dict(
        base="Qwen/Qwen2.5-Math-1.5B", dtype="float32", round_weights="bfloat16",
        pairs={"edge_v2_s0": ("grpo_edge_v2_s0_pragya", "ours"),
               "coin_s2": ("grpo_edge_random_v2_s2_pragya", "ours"),
               "edge_v2_s17_shaot": ("grpo_edge_v2_s17_shaot_pragya", "shaotmpl"),
               "coin_s17_shaot": ("grpo_edge_random_v2_s17_shaot_pragya", "shaotmpl")},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    # Amendment 4: fp32 for the remaining 1.5B pairs (coin-flip Shao-template guard run, C4 mixed runs)
    "1p5b_fp32_more": dict(
        base="Qwen/Qwen2.5-Math-1.5B", dtype="float32",
        pairs={"coin_s17_shaot": ("grpo_edge_random_v2_s17_shaot_pragya", "shaotmpl"),
               "mixed_s17": ("grpo_edge_v2_s17_mixed_pragya", "ours"),
               "mixed_s18": ("grpo_edge_v2_s18_mixed_pragya", "ours")},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    # Amendment 4: R1 in the other two precisions (Shao export is fp32 master weights)
    "1p5b_shaorec_fp32": dict(
        base="Qwen/Qwen2.5-Math-1.5B", dtype="float32",
        pairs={t: (f"shao15_{t}_step150", "shaotmpl") for t in ("random_s1", "random_s2", "gt_s1")},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    "1p5b_shaorec_bf16w": dict(
        base="Qwen/Qwen2.5-Math-1.5B", dtype="float32", round_weights="bfloat16",
        pairs={t: (f"shao15_{t}_step150", "shaotmpl") for t in ("random_s1", "random_s2", "gt_s1")},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    # Step 4: Shao et al.'s code at 1.5B, step 150 (trained under qwen25-math-cot)
    "1p5b_shaorec": dict(
        base="Qwen/Qwen2.5-Math-1.5B",
        pairs={t: (f"shao15_{t}_step150", "shaotmpl") for t in ("random_s1", "random_s2", "gt_s1")},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    # Amendment 5: bf16w for the remaining 1.5B runs
    "1p5b_bf16w_more": dict(
        base="Qwen/Qwen2.5-Math-1.5B", dtype="float32", round_weights="bfloat16",
        pairs={"edge_v2_s2": ("grpo_edge_v2_s2_pragya", "ours"),
               **{f"mixed_s{s}": (f"grpo_edge_v2_s{s}_mixed_pragya", "ours") for s in (17, 18, 19, 20)}},
        own={"ours": "base_dec_plain_150.jsonl", "shaotmpl": "base15_shaotmpl_150.jsonl",
             "sober": "base15_sober_150.jsonl", "none": "base15_none_150.jsonl", "fs4": "base15_fs4_150.jsonl"},
        n=150),
    "7b": dict(
        base="Qwen/Qwen2.5-Math-7B",
        pairs={"random150": ("random", "shaotmpl"), "format150": ("format", "shaotmpl"),
               "gt150": ("ground_truth", "shaotmpl")},
        own={"ours": "base7b_ours_500.jsonl", "shaotmpl": "base7b_shaotmpl_500.jsonl",
             "sober": "base7b_sober_500.jsonl", "none": "base7b_none_500.jsonl", "fs4": "base7b_fs4_500.jsonl"},
        n=150),
}

# Amendment 5: 7B in bf16w (released bf16 weights, fp32 arithmetic), one checkpoint per job (2 x 30.5 GB fits an A100)
for _m in ("random150", "gt150", "format150"):
    SIZES[f"7b_bf16w_{_m}"] = dict(SIZES["7b"], dtype="float32", round_weights="bfloat16",
                                   pairs={_m: SIZES["7b"]["pairs"][_m]})
# Amendment 5 Q2: Qwen2.5-1.5B (general), bf16w; fixed text = its own Base sample 0 under qwen-boxed.
_Q2_OWN = {"ours": "qwen15gen_qwen-boxed_150.jsonl", "shaotmpl": "qwen15gen_qwen25-math-cot_150.jsonl",
           "sober": "qwen15gen_sober_150.jsonl", "none": "qwen15gen_none_150.jsonl",
           "fs4": "qwen15gen_qwen-fewshot4_150.jsonl"}
for _a, _arm in (("true", "grpo_q2_edge"), ("coin", "grpo_q2_edge_random")):
    SIZES[f"q2_bf16w_{_a}"] = dict(base="Qwen/Qwen2.5-1.5B", dtype="float32", round_weights="bfloat16",
                                   pairs={f"{_a}_s{_s}": (f"{_arm}_s{_s}_pragya", "ours") for _s in range(4)},
                                   own=_Q2_OWN, n=150)


def prompt(problem: str, fmt: str) -> str:
    return CHAT_NOSYS.format(problem=problem) if fmt == "chat-nosys" else render_prompt(problem, TMPL[fmt])


def compute(size: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = SIZES[size]
    problems = {json.loads(l)["unique_id"]: json.loads(l)["problem"]
                for l in (ROOT / "data/math500_test.jsonl").read_text().splitlines() if l.strip()}
    own = {}
    for fmt, fn in cfg["own"].items():
        own[fmt] = {}
        for line in (R / fn).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                own[fmt][r["unique_id"]] = r["samples"][0]["text"]
    ids = list(own["ours"])[: cfg["n"]]

    tok = AutoTokenizer.from_pretrained(cfg["base"])
    kw = dict(torch_dtype=getattr(torch, cfg.get("dtype", "bfloat16")), attn_implementation="sdpa")
    base = AutoModelForCausalLM.from_pretrained(cfg["base"], **kw).cuda().eval()
    trained = {}
    for name, (src, _) in list(cfg["pairs"].items()):
        path = stella(src) if size.startswith("7b") else str(ROOT / src)
        if not size.startswith("7b") and not (ROOT / src / "config.json").exists():
            print("missing, skipped:", name, path, flush=True)
            del cfg["pairs"][name]
            continue
        trained[name] = AutoModelForCausalLM.from_pretrained(path, **kw).cuda().eval()
        if cfg.get("round_weights"):
            rd = getattr(torch, cfg["round_weights"])
            for prm in trained[name].parameters():
                prm.data = prm.data.to(rd).to(prm.dtype)
        print("loaded", name, path, "dtype", next(trained[name].parameters()).dtype,
              "rounded" if cfg.get("round_weights") else "", flush=True)

    out = {"size": size, "pairs": {k: v[1] for k, v in cfg["pairs"].items()}, "ids": ids, "rows": []}
    with torch.no_grad():
        for i, uid in enumerate(ids):
            p = problems[uid]
            for src in ["fixed", "own"]:
                for fmt in FORMATS:
                    if src == "fixed":
                        resp = own["ours"][uid]
                    elif fmt in own:
                        resp = own[fmt][uid]
                    else:
                        continue
                    pid = tok(prompt(p, fmt), add_special_tokens=False).input_ids
                    rid = tok(resp, add_special_tokens=False).input_ids[:MAX_RESP]
                    if len(rid) < 2:
                        continue
                    x = torch.tensor([pid + rid], device="cuda")
                    lp, lr = len(pid), len(rid)
                    ob = base(x, output_hidden_states=True)
                    # positions predicting response tokens: lp-1 .. lp+lr-2
                    lb = torch.log_softmax(ob.logits[0, lp - 1: lp + lr - 1].float(), -1)
                    hb = [h[0] for h in ob.hidden_states]
                    row = {"uid": uid, "src": src, "fmt": fmt, "n_prompt": lp, "n_resp": lr}
                    for name, m in trained.items():
                        o = m(x, output_hidden_states=True)
                        lt = torch.log_softmax(o.logits[0, lp - 1: lp + lr - 1].float(), -1)
                        kl = (lt.exp() * (lt - lb)).sum(-1)  # KL(trained || base) per token
                        rel_resp, rel_last = [], []
                        for l, ht in enumerate(o.hidden_states):
                            d = (ht[0].float() - hb[l].float()).norm(dim=-1) / hb[l].float().norm(dim=-1).clamp_min(1e-6)
                            rel_resp.append(d[lp: lp + lr].mean().item())
                            rel_last.append(d[lp - 1].item())
                        row[name] = {"K": kl.mean().item(), "K_first32": kl[:32].mean().item(),
                                     "A_resp": rel_resp, "A_last_prompt": rel_last}
                        del o, lt, kl
                    out["rows"].append(row)
                    del ob, lb, hb
            if i % 10 == 0:
                print(f"{i}/{len(ids)}", flush=True)
    (R / f"gating_kl_{size}_raw.json").write_text(json.dumps(out) + "\n")
    print("saved", R / f"gating_kl_{size}_raw.json")


def boot_ratio(a: list, b: list, reps: int = 2000, seed: int = 0):
    """log(mean a / mean b), paired bootstrap over problems."""
    rng = random.Random(seed)
    n = len(a)
    est = math.log(sum(a) / sum(b))
    bs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        bs.append(math.log(sum(a[i] for i in idx) / sum(b[i] for i in idx)))
    bs.sort()
    return est, bs[int(0.025 * reps)], bs[int(0.975 * reps)]


def analyze() -> None:
    res = {}
    sweep = json.loads((R / "template_sweep.json").read_text())
    for size in ["1p5b", "7b", "1p5b_mixed", "1p5b_shaorec", "1p5b_fp32", "1p5b_bf16w", "1p5b_fp32_more",
                 "1p5b_shaorec_fp32", "1p5b_shaorec_bf16w", "1p5b_bf16w_more",
                 "7b_bf16w_random150", "7b_bf16w_gt150", "7b_bf16w_format150", "q2_bf16w_true", "q2_bf16w_coin"]:
        f = R / f"gating_kl_{size}_raw.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        res[size] = {}
        print(f"\n== {size}")
        for name, train_fmt in d["pairs"].items():
            r = {}
            for src in ["fixed", "own"]:
                K = {fmt: {row["uid"]: row[name]["K"] for row in d["rows"] if row["src"] == src and row["fmt"] == fmt}
                     for fmt in FORMATS}
                K = {k: v for k, v in K.items() if v}
                uids = [u for u in d["ids"] if all(u in v for v in K.values())]
                means = {fmt: sum(K[fmt][u] for u in uids) / len(uids) for fmt in K}
                est, lo, hi = boot_ratio([K[train_fmt][u] for u in uids], [K["none"][u] for u in uids])
                r[src] = {"mean_K": means, "ratio_train_over_none": math.exp(est),
                          "log_ratio_ci": [lo, hi], "G1_pass": math.exp(est) > 2 and lo > 0, "n": len(uids)}
                print(f"  {name:18s} [{src:5s}] train={train_fmt:8s} "
                      + "  ".join(f"{fmt} {means[fmt]:.4f}" for fmt in K)
                      + f"   ratio {math.exp(est):.2f} [{math.exp(lo):.2f}, {math.exp(hi):.2f}]  G1 {'PASS' if r[src]['G1_pass'] else 'fail'}")
            # layer profile, fixed text: train format vs none
            def prof(fmt, key):
                rows = [row for row in d["rows"] if row["src"] == "fixed" and row["fmt"] == fmt]
                L = len(rows[0][name][key])
                return [sum(row[name][key][l] for row in rows) / len(rows) for l in range(L)]
            r["A_resp_train"], r["A_resp_none"] = prof(train_fmt, "A_resp"), prof("none", "A_resp")
            r["A_last_train"], r["A_last_none"] = prof(train_fmt, "A_last_prompt"), prof("none", "A_last_prompt")
            L = len(r["A_resp_train"])
            print("     A_resp by layer (train/none): " + " ".join(
                f"L{l}:{r['A_resp_train'][l]:.3f}/{r['A_resp_none'][l]:.3f}" for l in range(0, L, max(1, L // 7))))
            res[size][name] = r
    # G3: 7B K ratio vs transfer ratio
    if "7b" in res:
        xs, ys = [], []
        tr = sweep.get("transfer", {})
        for name in res["7b"]:
            m = res["7b"][name]["fixed"]["mean_K"]
            for fmt in ["ours", "sober", "none", "fs4"]:
                t = tr.get(name, {}).get("ratios", {}).get(fmt)
                if t is not None and fmt in m:
                    xs.append(m[fmt] / m["shaotmpl"]); ys.append(t)
        if len(xs) >= 4:
            rk = lambda v: [sorted(v).index(x) for x in v]
            a, b = rk(xs), rk(ys); n = len(a)
            ma, mb = sum(a) / n, sum(b) / n
            rho = sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(
                sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
            res["G3"] = {"points": list(zip(xs, ys)), "spearman": rho}
            print(f"\nG3 Spearman(K_t/K_train, transfer ratio T_t) over {n} points: {rho:+.2f}")
    (R / "gating_kl.json").write_text(json.dumps(res, indent=1) + "\n")
    print("saved results/gating_kl.json")


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        compute(sys.argv[2])
    else:
        analyze()
