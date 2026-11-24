import glob
import json
import os
import struct
import sys

import numpy as np

HF = "/scratch/cse/dual/cs5221139/hf_cache/hub"
ROOT = "/scratch/cse/dual/cs5221139/col864_project"


def tensors(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            hdr = json.loads(h.read(n).decode("utf-8"))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            out[k] = (f, 8 + n, v)
    return out


def load_bf16_bits(entry):
    f, off, v = entry
    a, b = v["data_offsets"]
    mm = np.memmap(f, dtype=np.uint8, mode="r", offset=off + a, shape=(b - a,))
    if v["dtype"] == "BF16":
        return mm.view(np.uint16)
    if v["dtype"] == "F32":
        return (mm.view(np.uint32) >> 16).astype(np.uint16), True
    raise ValueError(v["dtype"])


def snap(repo):
    s = sorted(glob.glob(os.path.join(HF, "models--" + repo.replace("/", "--"), "snapshots", "*")))
    return [p for p in s if os.path.exists(os.path.join(p, "config.json"))][-1]


def compare(base_dir, ck_dir, keys_filter):
    bt, ct = tensors(base_dir), tensors(ck_dir)
    dtypes = sorted({v[2]["dtype"] for v in ct.values()})
    same = total = 0
    mlp_same = mlp_total = 0
    for k, entry in ct.items():
        bk = k
        if bk not in bt:
            continue
        if not keys_filter(k):
            continue
        bb = load_bf16_bits(bt[bk])
        if isinstance(bb, tuple):
            bb = bb[0]
        f, off, v = entry
        a, b2 = v["data_offsets"]
        mm = np.memmap(f, dtype=np.uint8, mode="r", offset=off + a, shape=(b2 - a,))
        if v["dtype"] == "F32":
            cb = mm.view(np.uint32)
            eq = int(np.count_nonzero(cb == (bb.astype(np.uint32) << 16)))
        else:
            cb = mm.view(np.uint16)
            eq = int(np.count_nonzero(cb == bb))
        same += eq
        total += cb.size
        if ".mlp." in k:
            mlp_same += eq
            mlp_total += cb.size
    return dtypes, same, total, mlp_same, mlp_total


def main():
    which = sys.argv[1:]
    qbase = snap("Qwen/Qwen2.5-Math-1.5B")
    cands = {
        "phaseD_edge_gold(grpo_edge_v2)": (qbase, os.path.join(ROOT, "grpo_edge_v2")),
        "phaseD_edge_random": (qbase, os.path.join(ROOT, "grpo_edge_random_v2")),
        "phaseE_qwen200_boxed_only": (qbase, os.path.join(ROOT, "ckpts", "qwen200_boxed_only")),
        "phaseE_qwen_boxed_only_100": (qbase, os.path.join(ROOT, "ckpts", "qwen_boxed_only")),
        "phaseE_llama_gt": (snap("unsloth/Llama-3.2-3B"), os.path.join(ROOT, "ckpts", "llama_gt")),
        "phaseE_gemma_boxed_only": (snap("google/gemma-4-E2B"), os.path.join(ROOT, "ckpts", "gemma_boxed_only")),
    }
    for name, (b, c) in cands.items():
        if which and not any(w in name for w in which):
            continue
        if not glob.glob(os.path.join(c, "*.safetensors")):
            print(name, "NO_SAFETENSORS", c)
            continue
        flt = (lambda k: "layers." in k and (".mlp." in k or "self_attn" in k))
        dtypes, s, t, ms, mt = compare(b, c, flt)
        print("%-34s ckpt_dtype=%s  unchanged(all decoder)=%.4f  unchanged(mlp)=%.4f  n=%d" % (
            name, ",".join(dtypes), s / max(1, t), ms / max(1, mt), t), flush=True)


main()
