"""Controls for the step-3 context-dependence result (prereg_gating_recipe.md, Amendment 1: C1, C2, C3).

C1  Base + R, R a Gaussian direction with the per-tensor Frobenius norm of the true update (trained - Base),
    at scale 1 and at a scale (doubling) where its K under the training template reaches >= half the trained K.
    K_t on the fixed text in all 6 formats.
C2  Base per-token entropy H_t on the same response tokens (fixed and own text).
C3  Template components switched on/off (S system turn, M chat markers, I boxed instruction), fixed text,
    K and layer profile A(l) for the trained models.

Usage:
  python scripts/gating_controls.py compute {1p5b|7b}   # GPU -> results/gating_controls_<size>_raw.json
  python scripts/gating_controls.py analyze             # CPU -> results/gating_controls.json
"""
from __future__ import annotations

import itertools
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gating_kl import FORMATS, MAX_RESP, SIZES, prompt, stella  # noqa: E402

R = ROOT / "results"
SYS_OURS = "You are a helpful assistant."
INSTR = "Please reason step by step, and put your final answer within \\boxed{}."

C1_PAIRS = {"1p5b": ["edge_v2_s0", "edge_v2_s17_shaot", "coin_s2"], "7b": ["gt150", "random150"],
            "1p5b_shaorec": ["random_s1", "random_s2", "gt_s1"],
            "1p5b_fp32": ["edge_v2_s0", "edge_v2_s17_shaot", "coin_s2"],  # Amendment 3: C1 in fp32
            # Amendment 5: bf16w (deployed weights, fp32 arithmetic); the random update is rounded to bf16 too
            "1p5b_bf16w": ["edge_v2_s0", "edge_v2_s17_shaot", "coin_s2"],
            "1p5b_shaorec_bf16w": ["random_s1", "random_s2", "gt_s1"],
            "7b_bf16w_random150": ["random150"], "7b_bf16w_gt150": ["gt150"],
            "q2_bf16w_true": ["true_s0"], "q2_bf16w_coin": ["coin_s0"]}
C3_PAIRS = {"1p5b": ["edge_v2_s0", "edge_v2_s2", "coin_s2", "edge_v2_s17_shaot"], "7b": ["gt150", "random150"],
            "1p5b_shaorec": ["random_s1", "random_s2", "gt_s1"], "1p5b_fp32": [],
            "1p5b_bf16w": ["edge_v2_s0", "coin_s2", "edge_v2_s17_shaot"],
            "1p5b_shaorec_bf16w": ["random_s1", "random_s2", "gt_s1"],
            "7b_bf16w_random150": ["random150"], "7b_bf16w_gt150": ["gt150"],
            "q2_bf16w_true": ["true_s0"], "q2_bf16w_coin": ["coin_s0"]}


def combo_prompt(problem: str, family: str, S: int, M: int, I: int = 0) -> str:
    """family 'ours': S = system turn "You are a helpful assistant.", I = boxed instruction in the user turn.
    family 'shaotmpl': S = the boxed instruction as system turn (I unused). M = chat markers.
    (1,1,1) for ours == QWEN_BOXED; (1,1) for shaotmpl == QWEN25_MATH_COT."""
    sys_text = SYS_OURS if family == "ours" else INSTR
    user = problem + (("\n" + INSTR) if (family == "ours" and I) else "")
    if M:
        head = f"<|im_start|>system\n{sys_text}<|im_end|>\n" if S else ""
        return head + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
    return ((sys_text + "\n\n") if S else "") + user + "\n"


def combos(family: str):
    if family == "ours":
        return [dict(S=s, M=m, I=i) for s, m, i in itertools.product([0, 1], repeat=3)]
    return [dict(S=s, M=m) for s, m in itertools.product([0, 1], repeat=2)]


def cname(c: dict) -> str:
    return "".join(f"{k}{v}" for k, v in c.items())


def compute(size: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = SIZES[size]
    raw = json.loads((R / f"gating_kl_{size}_raw.json").read_text())
    ids = raw["ids"]
    problems = {json.loads(l)["unique_id"]: json.loads(l)["problem"]
                for l in (ROOT / "data/math500_test.jsonl").read_text().splitlines() if l.strip()}
    own = {}
    for fmt, fn in cfg["own"].items():
        own[fmt] = {}
        for line in (R / fn).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                own[fmt][r["unique_id"]] = r["samples"][0]["text"]
    tok = AutoTokenizer.from_pretrained(cfg["base"])
    kw = dict(torch_dtype=getattr(torch, cfg.get("dtype", "bfloat16")), attn_implementation="sdpa")
    base = AutoModelForCausalLM.from_pretrained(cfg["base"], **kw).cuda().eval()
    base_params = dict(base.named_parameters())
    rd = getattr(torch, cfg["round_weights"]) if cfg.get("round_weights") else None

    def load_trained(path):
        m = AutoModelForCausalLM.from_pretrained(path, **kw).cuda().eval()
        if rd is not None:
            for prm in m.parameters():
                prm.data = prm.data.to(rd).to(prm.dtype)
        return m

    def seq(p_text: str, resp: str):
        pid = tok(p_text, add_special_tokens=False).input_ids
        rid = tok(resp, add_special_tokens=False).input_ids[:MAX_RESP]
        return pid, rid

    @torch.no_grad()
    def score(model, pid, rid, want_layers=False):
        x = torch.tensor([pid + rid], device="cuda")
        lp, lr = len(pid), len(rid)
        ob = base(x, output_hidden_states=want_layers)
        lb = torch.log_softmax(ob.logits[0, lp - 1: lp + lr - 1].float(), -1)
        ent = -(lb.exp() * lb).sum(-1).mean().item()
        if model is None:
            return {"H": ent}
        o = model(x, output_hidden_states=want_layers)
        lt = torch.log_softmax(o.logits[0, lp - 1: lp + lr - 1].float(), -1)
        out = {"K": (lt.exp() * (lt - lb)).sum(-1).mean().item(), "H": ent}
        if want_layers:
            A = []
            for l, ht in enumerate(o.hidden_states):
                hb = ob.hidden_states[l][0].float()
                d = (ht[0].float() - hb).norm(dim=-1) / hb.norm(dim=-1).clamp_min(1e-6)
                A.append(d[lp: lp + lr].mean().item())
            out["A_resp"] = A
        return out

    out = {"size": size, "ids": ids, "entropy": [], "c1": {}, "c3": {}}

    # ---- C2: Base entropy, fixed and own text, 6 formats ----
    for uid in ids:
        for src in ["fixed", "own"]:
            for fmt in FORMATS:
                if src == "fixed":
                    resp = own["ours"][uid]
                elif fmt in own:
                    resp = own[fmt][uid]
                else:
                    continue
                pid, rid = seq(prompt(problems[uid], fmt), resp)
                if len(rid) >= 2:
                    out["entropy"].append({"uid": uid, "src": src, "fmt": fmt, **score(None, pid, rid)})
    print("C2 done", flush=True)

    def path_of(name):
        src = cfg["pairs"][name][0]
        return stella(src) if size.startswith("7b") else str(ROOT / src)

    # ---- C3: template components, trained models ----
    for name in C3_PAIRS[size]:
        fam = cfg["pairs"][name][1]
        m = load_trained(path_of(name))
        rows = []
        for uid in ids:
            for c in combos(fam):
                pid, rid = seq(combo_prompt(problems[uid], fam, **c), own["ours"][uid])
                if len(rid) >= 2:
                    rows.append({"uid": uid, "combo": cname(c), **score(m, pid, rid, want_layers=True)})
        out["c3"][name] = {"family": fam, "rows": rows}
        del m
        torch.cuda.empty_cache()
        print("C3 done", name, flush=True)

    # ---- C1: norm-matched random update ----
    for name in C1_PAIRS[size]:
        train_fmt = cfg["pairs"][name][1]
        # trained weights in their stored precision (fp32 at 1.5B, bf16 at 7B), delta in fp32
        tm = AutoModelForCausalLM.from_pretrained(path_of(name), torch_dtype="auto").cuda().eval()
        norms = {}
        for n_, p in tm.named_parameters():
            norms[n_] = (p.detach().float() - base_params[n_].detach().float()).norm().item()
        del tm
        torch.cuda.empty_cache()
        rm = AutoModelForCausalLM.from_pretrained(cfg["base"], **kw).cuda().eval()
        rparams = dict(rm.named_parameters())

        @torch.no_grad()
        def set_scale(s: float):
            for i, (n_, p) in enumerate(rparams.items()):
                g = torch.Generator(device="cuda").manual_seed(i)
                r = torch.randn(p.shape, generator=g, device="cuda", dtype=torch.float32)
                r *= norms[n_] / r.norm().clamp_min(1e-12)
                w = base_params[n_].float() + s * r
                p.copy_((w.to(rd) if rd is not None else w).to(p.dtype))

        k_tr = {row["uid"]: row[name]["K"] for row in raw["rows"] if row["src"] == "fixed" and row["fmt"] == train_fmt}
        calib = ids[:20]
        target = sum(k_tr[u] for u in calib) / len(calib)
        scales, s = [1.0], 1.0
        while True:
            set_scale(s)
            kr = sum(score(rm, *seq(prompt(problems[u], train_fmt), own["ours"][u]))["K"] for u in calib) / len(calib)
            print(f"C1 {name} scale {s:g}: K_train-fmt {kr:.2e} (trained {target:.2e})", flush=True)
            if kr >= target / 2 or s >= 4096:
                break
            s *= 2
        if s != 1.0:
            scales.append(s)
        res = {"norm_total": math.sqrt(sum(v * v for v in norms.values())), "scales": {}}
        for s in scales:
            set_scale(s)
            rows = []
            for uid in ids:
                for fmt in FORMATS:
                    pid, rid = seq(prompt(problems[uid], fmt), own["ours"][uid])
                    if len(rid) >= 2:
                        rows.append({"uid": uid, "fmt": fmt, **score(rm, pid, rid)})
            res["scales"][str(s)] = rows
        out["c1"][name] = res
        del rm, rparams
        torch.cuda.empty_cache()
        print("C1 done", name, flush=True)

    (R / f"gating_controls_{size}_raw.json").write_text(json.dumps(out) + "\n")
    print("saved", R / f"gating_controls_{size}_raw.json")


def _boot_logdiff(a1, b1, a2, b2, reps=2000, seed=0):
    """log(sum a1/sum b1) - log(sum a2/sum b2), paired bootstrap over problems."""
    rng = random.Random(seed)
    n = len(a1)
    f = lambda idx: (math.log(sum(a1[i] for i in idx) / sum(b1[i] for i in idx))
                     - math.log(sum(a2[i] for i in idx) / sum(b2[i] for i in idx)))
    est = f(range(n))
    bs = sorted(f([rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return est, bs[int(0.025 * reps)], bs[int(0.975 * reps)]


def analyze() -> None:
    res = {}
    for size in ["1p5b", "7b", "1p5b_shaorec", "1p5b_fp32", "1p5b_bf16w", "1p5b_shaorec_bf16w",
                 "7b_bf16w_random150", "7b_bf16w_gt150", "q2_bf16w_true", "q2_bf16w_coin"]:
        f = R / f"gating_controls_{size}_raw.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        raw = json.loads((R / f"gating_kl_{size}_raw.json").read_text())
        res[size] = {}
        print(f"\n===== {size}")
        # C2
        H = {}
        for src in ["fixed", "own"]:
            H[src] = {fmt: (lambda v: sum(v) / len(v) if v else None)(
                [r["H"] for r in d["entropy"] if r["src"] == src and r["fmt"] == fmt]) for fmt in FORMATS}
        res[size]["C2_entropy"] = H
        print("C2 Base entropy (fixed): " + "  ".join(f"{k} {v:.3f}" for k, v in H["fixed"].items() if v is not None))
        print("C2 Base entropy (own):   " + "  ".join(f"{k} {v:.3f}" for k, v in H["own"].items() if v is not None))
        for name, train_fmt in raw["pairs"].items():
            Kf = {fmt: sum(r[name]["K"] for r in raw["rows"] if r["src"] == "fixed" and r["fmt"] == fmt) / len(raw["ids"])
                  for fmt in FORMATS}
            print(f"  K/H {name:18s} " + "  ".join(f"{fmt} {Kf[fmt] / H['fixed'][fmt]:.4f}" for fmt in FORMATS))
            res[size].setdefault("C2_K_over_H", {})[name] = {fmt: Kf[fmt] / H["fixed"][fmt] for fmt in FORMATS}
        # C1
        res[size]["C1"] = {}
        for name, c1 in d["c1"].items():
            train_fmt = raw["pairs"][name]
            kt = {(r["uid"]): r[name]["K"] for r in raw["rows"] if r["src"] == "fixed" and r["fmt"] == train_fmt}
            kn = {(r["uid"]): r[name]["K"] for r in raw["rows"] if r["src"] == "fixed" and r["fmt"] == "none"}
            out = {}
            for s, rows in c1["scales"].items():
                rt = {r["uid"]: r["K"] for r in rows if r["fmt"] == train_fmt}
                rn = {r["uid"]: r["K"] for r in rows if r["fmt"] == "none"}
                means = {fmt: sum(r["K"] for r in rows if r["fmt"] == fmt) / len([1 for r in rows if r["fmt"] == fmt])
                         for fmt in FORMATS}
                u = [x for x in d["ids"] if x in rt and x in rn and x in kt and x in kn]
                est, lo, hi = _boot_logdiff([kt[x] for x in u], [kn[x] for x in u], [rt[x] for x in u], [rn[x] for x in u])
                ratio_r = sum(rt[x] for x in u) / sum(rn[x] for x in u)
                ratio_t = sum(kt[x] for x in u) / sum(kn[x] for x in u)
                passed = math.exp(est) >= 2 and lo > 0
                out[s] = {"mean_K_random": means, "ratio_random": ratio_r, "ratio_trained": ratio_t,
                          "trained_over_random": math.exp(est), "log_ci": [lo, hi], "C1_pass": passed}
                print(f"C1 {name:18s} scale {float(s):6g}: random K_train {means[train_fmt]:.2e} ratio {ratio_r:5.2f}"
                      f"  | trained ratio {ratio_t:5.2f}  -> trained/random {math.exp(est):5.2f} "
                      f"[{math.exp(lo):.2f}, {math.exp(hi):.2f}] {'PASS' if passed else 'fail'}")
                print("      random K by format: " + "  ".join(f"{k} {v:.2e}" for k, v in means.items()))
            res[size]["C1"][name] = out
        # C3
        res[size]["C3"] = {}
        for name, c3 in d["c3"].items():
            fam = c3["family"]
            names = [cname(c) for c in combos(fam)]
            K = {c: sum(r["K"] for r in c3["rows"] if r["combo"] == c) / len([1 for r in c3["rows"] if r["combo"] == c])
                 for c in names}
            full, empty = names[-1], names[0]
            frac = {c: (K[c] - K[empty]) / (K[full] - K[empty]) if K[full] != K[empty] else float("nan") for c in names}
            A = {}
            for c in names:
                rows = [r for r in c3["rows"] if r["combo"] == c]
                L = len(rows[0]["A_resp"])
                A[c] = [sum(r["A_resp"][l] for r in rows) / len(rows) for l in range(L)]
            res[size]["C3"][name] = {"family": fam, "K": K, "frac_recovered": frac, "A_resp": A}
            print(f"C3 {name:18s} ({fam}) " + "  ".join(f"{c} {K[c]:.4f} ({frac[c]:+.2f})" for c in names))
            L = len(A[full])
            for c in names:
                print(f"      A {c}: " + " ".join(f"L{l}:{A[c][l]:.3f}" for l in range(0, L, max(1, L // 7))))
    (R / "gating_controls.json").write_text(json.dumps(res, indent=1) + "\n")
    print("saved results/gating_controls.json")


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        compute(sys.argv[2])
    else:
        analyze()
