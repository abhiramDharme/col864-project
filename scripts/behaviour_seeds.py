"""Which behaviour tracks the pass@1 gain across random-reward seeds?

Random-reward runs differ only by chance (seed / reward seed / num_iterations / epsilon), yet their
pass@1 gains range from about -0.07 to +0.09. If behaviour X mediates the gain, X must shift up in the
seeds that gained and down in the seeds that lost. A behaviour that merely co-occurs with gains will not.

For every eval file (150 MATH problems x 64 samples) this scores per-sample behaviours, averages them
per problem, then per run (equal weight per problem), and takes the change from Base. Across random
runs it correlates each behaviour change with the run's pass@1 gain (Pearson, permutation p-value,
Holm correction over behaviours), and shows where the true-reward Edge v2 runs sit.

Per-sample features are cached under results/behaviour_cache/ so newly finished runs are cheap to add.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CACHE = RES / "behaviour_cache"
MAX_TOKENS = 3072  # eval150-fast SamplingParams max_tokens

CODE_RE = re.compile(r"```\s*(python|py)\b", re.I)
OUTPUT_RE = re.compile(r"```\s*output\b", re.I)
VERIFY_RE = re.compile(
    r"\b(verif(y|ied|ying|ication)|double[- ]check\w*|let'?s check|let me check|check(ing)? (our|the|this|that) "
    r"(answer|solution|result|work)|confirm(s|ed|ing)?|sanity check)\b",
    re.I,
)
WORD_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------- per-sample features

def ngrams(words, n):
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def sample_features(text: str, problem: str, n_tokens: int, finish_reason: str | None = None) -> dict:
    boxed = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]
    words = WORD_RE.findall(text.lower())[:50]
    pgrams = ngrams(WORD_RE.findall(problem.lower()), 4)
    open_grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    restate = sum(g in pgrams for g in open_grams) / len(open_grams) if open_grams else 0.0
    return {
        "tokens": n_tokens,
        # exact when the eval stored vLLM's finish_reason; otherwise (Base, Colab writer) a token-count proxy
        "truncated": float(finish_reason == "length") if finish_reason else float(n_tokens >= MAX_TOKENS - 8),
        "code": float(bool(CODE_RE.search(text))),
        "code_output": float(bool(OUTPUT_RE.search(text))),
        "verify": float(bool(VERIFY_RE.search(text))),
        # verification wording outside the "let's confirm with Python" pattern
        "verify_nocode": float(bool(VERIFY_RE.search(text)) and not CODE_RE.search(text)),
        "has_boxed": float(bool(boxed)),
        "boxed_once": float(len(boxed) == 1),
        "multi_boxed": float(len(boxed) > 1),
        # early commitment: where the first boxed answer appears (fraction of the response); None if absent
        "first_boxed_pos": (boxed[0] / max(1, len(text))) if boxed else None,
        # tokens-ish written after the first boxed answer (chars, as share of response)
        "post_answer_share": (1 - boxed[0] / max(1, len(text))) if boxed else None,
        "restate": restate,
    }


def tokenizer():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-1.5B")


def load_rows(name: str) -> dict[str, dict]:
    rows = [json.loads(line) for line in (RES / name).read_text().splitlines() if line.strip()]
    return {r["unique_id"]: r for r in rows}


def cached_features(name: str, problems: dict[str, str], tok_holder: list) -> dict:
    CACHE.mkdir(exist_ok=True)
    src = RES / name
    cpath = CACHE / (name.replace(".jsonl", "") + ".json")
    if cpath.exists() and cpath.stat().st_mtime >= src.stat().st_mtime:
        return json.loads(cpath.read_text())
    if not tok_holder:
        tok_holder.append(tokenizer())
    tok = tok_holder[0]
    rows = load_rows(name)
    missing = sum("text" not in s for r in rows.values() for s in r["samples"])
    if missing:
        raise ValueError(f"{name}: {missing} samples without text (old compact format keeps text only for "
                         "the first 4 + correct samples, which biases behaviour toward accuracy)")
    out = {}
    for uid, r in rows.items():
        texts = [s["text"] for s in r["samples"]]
        lens = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]
        out[uid] = {
            "preds": [s.get("pred") for s in r["samples"]],
            "correct": [bool(s["correct"]) for s in r["samples"]],
            "feats": [sample_features(t, problems[uid], n, s.get("finish_reason"))
                      for t, n, s in zip(texts, lens, r["samples"])],
        }
    cpath.write_text(json.dumps(out))
    print(f"  cached {name}", file=sys.stderr)
    return out


# ---------------------------------------------------------------- per-run aggregation

SAMPLE_KEYS = ["tokens", "truncated", "code", "code_output", "verify", "verify_nocode", "has_boxed",
               "boxed_once", "multi_boxed", "first_boxed_pos", "post_answer_share", "restate"]
LABELS = {
    "tokens": "response length (tokens)",
    "truncated": "hit the 3072-token cap",
    "code": "code-style reasoning (```python)",
    "code_output": "fake ```output block",
    "verify": "self-verification wording",
    "verify_nocode": "verification wording, no code",
    "has_boxed": "any \\boxed answer",
    "boxed_once": "exactly one \\boxed",
    "multi_boxed": ">1 \\boxed",
    "first_boxed_pos": "first \\boxed position (0=start)",
    "post_answer_share": "share of text after first \\boxed",
    "restate": "opening restates problem (4-gram)",
    "maj_agree": "agrees with Base majority answer",
    "maj_agree_right": "  ...on Base-majority-right problems",
    "maj_agree_wrong": "  ...on Base-majority-wrong problems",
    "ans_entropy": "answer entropy across 64 samples",
    "n_distinct": "distinct answers across 64 samples",
    "train_entropy": "training entropy, 2nd half (log)",
    "train_clip": "training clip fraction (log)",
}


def train_log(tag_file: str) -> dict:
    """Run-level training covariates from results/train_stats_<arm>.json (None if absent)."""
    arm = tag_file.replace("_150_full.jsonl", "").replace("_150.jsonl", "")
    path = RES / f"train_stats_{arm}.json"
    if not path.exists():
        return {"train_entropy": None, "train_clip": None}
    h = [x for x in json.loads(path.read_text())["log_history"] if "entropy" in x]
    half = h[len(h) // 2:]
    return {"train_entropy": sum(x["entropy"] for x in half) / len(half),
            "train_clip": sum(x["clip_ratio/region_mean"] for x in h) / len(h)}


def nanmean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def answer_entropy(preds):
    c = Counter(p if p not in (None, "") else "<none>" for p in preds)
    n = sum(c.values())
    return -sum(v / n * math.log(v / n) for v in c.values())


def base_majority(base: dict) -> tuple[dict, dict]:
    """Majority answer from Base samples[:32]; its correctness. Returns (majority, group)."""
    maj, group = {}, {}
    for uid, r in base.items():
        first = [(p, c) for p, c in zip(r["preds"][:32], r["correct"][:32]) if p not in (None, "")]
        if not first:
            continue
        top = Counter(p for p, _ in first).most_common(1)[0][0]
        maj[uid] = top
        group[uid] = "right" if any(c for p, c in first if p == top) else "wrong"
    return maj, group


def run_summary(feat: dict, maj: dict, group: dict, half: slice | None = None) -> dict:
    """Mean of per-problem means. half selects samples (Base uses samples[32:] for majority agreement)."""
    per = {k: [] for k in SAMPLE_KEYS}
    agree = {"all": [], "right": [], "wrong": []}
    ent, distinct, acc = [], [], []
    for uid, r in feat.items():
        for k in SAMPLE_KEYS:
            per[k].append(nanmean([f[k] for f in r["feats"]]))
        acc.append(sum(r["correct"]) / len(r["correct"]))
        ent.append(answer_entropy(r["preds"]))
        distinct.append(len(set(r["preds"])))
        if uid in maj:
            preds = r["preds"][half] if half else r["preds"]
            a = sum(p == maj[uid] for p in preds) / len(preds)
            agree["all"].append(a)
            agree[group[uid]].append(a)
    out = {k: nanmean(v) for k, v in per.items()}
    out.update({"pass1": nanmean(acc), "maj_agree": nanmean(agree["all"]), "maj_agree_right": nanmean(agree["right"]),
                "maj_agree_wrong": nanmean(agree["wrong"]), "ans_entropy": nanmean(ent),
                "n_distinct": nanmean(distinct)})
    return out


# ---------------------------------------------------------------- runs

def discover() -> list[tuple[str, str, str]]:
    """(tag, file, condition). Conditions: ni1, ni2, ni2_eps002 (random reward), edge (true reward)."""
    # Pragya runs only (Colab eval files keep partial text and their checkpoints are not here).
    # Prefer the full-text re-eval (<tag>_150_full.jsonl) when it exists.
    pat = re.compile(r"grpo_edge_(random_v2|v2)_s(\d+)(_ni2_eps002|_ni2)?_pragya$")
    tags = {}
    for p in RES.glob("grpo_edge_*_s*_pragya_150*.jsonl"):
        tag = p.name.replace("_150_full.jsonl", "").replace("_150.jsonl", "")
        if pat.match(tag) and (tag not in tags or p.name.endswith("_full.jsonl")):
            tags[tag] = p
    runs = []
    for tag, p in tags.items():
        m = pat.match(tag)
        if sum(1 for _ in p.open()) < 150:
            print(f"  skip {p.name}: incomplete", file=sys.stderr)
            continue
        with p.open() as fh:
            if any("text" not in s for s in json.loads(fh.readline())["samples"]):
                print(f"  skip {p.name}: compact format (no full text) - needs full-text re-eval", file=sys.stderr)
                continue
        cond = "edge" if m.group(1) == "v2" else {None: "ni1", "_ni2": "ni2", "_ni2_eps002": "ni2_eps002"}[m.group(3)]
        runs.append((f"{cond}_s{m.group(2)}", p.name, cond))
    order = ["ni1", "ni2", "ni2_eps002", "edge"]
    runs.sort(key=lambda r: (order.index(r[2]), int(r[0].rsplit("_s", 1)[1])))
    return runs


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def perm_p(x, y, n=20000, seed=0):
    rng = random.Random(seed)
    r0 = abs(pearson(x, y))
    yy = list(y)
    hits = 0
    for _ in range(n):
        rng.shuffle(yy)
        hits += abs(pearson(x, yy)) >= r0 - 1e-12
    return (hits + 1) / (n + 1)


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    m, adj, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        adj[k] = running
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=20000)
    ap.add_argument("--conds", default="ni1,ni2,ni2_eps002", help="random-reward conditions to include")
    args = ap.parse_args()

    base_rows = load_rows("base.jsonl")
    problems = {u: r["problem"] for u, r in base_rows.items()}
    tok_holder: list = []
    base = cached_features("base.jsonl", problems, tok_holder)
    maj, group = base_majority(base)
    b = run_summary(base, maj, group, half=slice(32, None))
    runs = [r for r in discover() if r[2] == "edge" or r[2] in args.conds.split(",")]
    summ = {tag: run_summary(cached_features(f, problems, tok_holder), maj, group) for tag, f, _ in runs}
    for tag, f, _ in runs:
        summ[tag].update(train_log(f))
    cond = {tag: c for tag, _, c in runs}

    keys = SAMPLE_KEYS + ["maj_agree", "maj_agree_right", "maj_agree_wrong", "ans_entropy", "n_distinct"]
    delta = {t: {k: s[k] - b[k] for k in keys + ["pass1"]} for t, s in summ.items()}
    # training covariates have no Base value: use the level itself
    for t, s in summ.items():
        delta[t].update({k: s[k] for k in ["train_entropy", "train_clip"]})
    keys = keys + ["train_entropy", "train_clip"]
    rand = [t for t in summ if cond[t] != "edge"]
    edge = [t for t in summ if cond[t] == "edge"]
    gain = [delta[t]["pass1"] for t in rand]

    print(f"Base majority groups: right={sum(g == 'right' for g in group.values())} "
          f"wrong={sum(g == 'wrong' for g in group.values())} (majority from Base samples[:32])")
    print(f"random-reward runs: n={len(rand)}  " + ", ".join(f"{c}={sum(cond[t] == c for t in rand)}"
                                                         for c in ["ni1", "ni2", "ni2_eps002"]))

    # per-run table of the main behaviours
    show = ["pass1", "code", "tokens", "verify", "first_boxed_pos", "restate", "maj_agree", "ans_entropy"]
    print("\nchange from Base per run")
    print(f"  {'run':20s}" + "".join(f"{k[:11]:>12s}" for k in show))
    print(f"  {'Base (level)':20s}" + "".join(f"{b[k]:12.3f}" for k in show))
    for t in rand + edge:
        print(f"  {t:20s}" + "".join(f"{delta[t][k]:+12.3f}" for k in show))

    # across-run correlation of behaviour change with pass@1 gain (random runs only)
    ps, rs, slopes = {}, {}, {}
    for k in keys:
        x = [delta[t][k] for t in rand]
        rs[k] = pearson(x, gain)
        ps[k] = perm_p(x, gain, args.perms)
        mg = sum(gain) / len(gain)
        mx = sum(x) / len(x)
        slopes[k] = sum((g - mg) * (v - mx) for g, v in zip(gain, x)) / sum((g - mg) ** 2 for g in gain)
    padj = holm(ps)
    eg = sum(delta[t]["pass1"] for t in edge) / len(edge)
    print(f"\nacross {len(rand)} random-reward runs: corr(behaviour change, pass@1 gain)")
    print(f"  Edge v2 mean pass@1 gain = {eg:+.3f}; 'pred@EdgeGain' = random-run regression line extrapolated to it")
    print(f"  {'behaviour':40s}{'r':>7s}{'p_perm':>9s}{'p_holm':>9s}{'slope/+0.1':>12s}{'pred@EdgeGain':>15s}{'Edge v2':>10s}")
    out_corr = {}
    for k in sorted(keys, key=lambda k: ps[k]):
        x = [delta[t][k] for t in rand]
        mx, mg = sum(x) / len(x), sum(gain) / len(gain)
        pred = mx + slopes[k] * (eg - mg)
        ev = sum(delta[t][k] for t in edge) / len(edge)
        print(f"  {LABELS[k]:40s}{rs[k]:+7.2f}{ps[k]:9.4f}{padj[k]:9.4f}{slopes[k] * 0.1:+12.4f}{pred:+15.4f}{ev:+10.4f}")
        out_corr[k] = {"r": rs[k], "p_perm": ps[k], "p_holm": padj[k], "slope_per_gain": slopes[k],
                       "pred_at_edge_gain": pred, "edge_delta": ev}

    # same, within condition, for the behaviours that matter most
    print("\nwithin-condition r (same behaviours), to check the pooled result isn't a condition effect")
    for c in ["ni1", "ni2", "ni2_eps002"]:
        ts = [t for t in rand if cond[t] == c]
        if len(ts) < 3:
            continue
        g = [delta[t]["pass1"] for t in ts]
        line = "  ".join(f"{k}={pearson([delta[t][k] for t in ts], g):+.2f}"
                         for k in ["code", "tokens", "verify", "maj_agree", "ans_entropy"])
        print(f"  {c:11s} n={len(ts)}  {line}")

    (RES / f"behaviour_seeds_{args.conds.replace(',', '+')}.json").write_text(json.dumps(
        {"base": b, "runs": {t: {"condition": cond[t], "level": summ[t], "delta": delta[t]} for t in summ},
         "corr_random_runs": out_corr, "n_random": len(rand)}, indent=2) + "\n")
    print(f"\nsaved results/behaviour_seeds_{args.conds.replace(',', '+')}.json")


if __name__ == "__main__":
    main()
