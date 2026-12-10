#!/usr/bin/env python3
"""Generate crisp 300-DPI plots and LaTeX formula PNGs for COL864 presentation.
Strict minimal cohesive palette matching the attached PPT:
  - Primary Navy Blue: #2B5B9E
  - Soft Steel Blue:   #7FA6D6
  - Warm Terracotta:   #C85A32  (single highlight / contrast accent)
  - Neutral Slate:     #8D99A6  (baselines / controls)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "font.size": 11.0,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.2,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "savefig.facecolor": "white",
    }
)

# Strict minimal 2-accent + neutral palette (NO rainbow!)
C_NAVY = "#2B5B9E"       # Primary (ours / GT / 7B)
C_SOFT = "#83A8D4"       # Secondary blue (1.5B / Format / Code)
C_PALE = "#C8DAF0"       # Pale blue tint
C_ACCENT = "#C85A32"     # Single warm contrast (Loop / Random / Template-bound)
C_GRAY = "#8C96A0"       # Neutral baseline / control
C_DARK = "#222B35"


def save_formula(tex: str, fname: str, fontsize: int = 20):
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.patch.set_alpha(0.0)
    fig.text(0.5, 0.5, tex, fontsize=fontsize, ha="center", va="center", color="#1A1A1A")
    fig.savefig(OUT / fname, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_formulas():
    save_formula(
        r"$R_i^{\mathrm{code}} = \bar{R}_{\mathrm{NL}} \;\Longrightarrow\; A_i(\mathrm{code}) \equiv 0$",
        "formula_codeneutral.png",
        fontsize=20,
    )
    save_formula(
        r"$A_i = \frac{R_i - \bar{R}}{\sigma_R + \epsilon}$",
        "formula_grpo.png",
        fontsize=20,
    )
    save_formula(
        r"$\mathrm{Transfer\ Ratio}(T) \;=\; \frac{\Delta \mathrm{Acc}(T)}{\Delta \mathrm{Acc}(T_{\mathrm{Shao}})}$",
        "formula_transfer.png",
        fontsize=20,
    )
    save_formula(
        r"$\mathrm{Context\ Ratio} \;=\; \frac{D_{\mathrm{KL}}\!\left(p_{\mathrm{trained}}(\cdot \mid T_{\mathrm{train}}) \;\|\; p_{\mathrm{base}}(\cdot \mid T_{\mathrm{train}})\right)}{D_{\mathrm{KL}}\!\left(p_{\mathrm{trained}}(\cdot \mid T_{\mathrm{none}}) \;\|\; p_{\mathrm{base}}(\cdot \mid T_{\mathrm{none}})\right)}$",
        "formula_kl_ratio.png",
        fontsize=17,
    )


def plot1_15b_decomp():
    """Qwen2.5-Math-1.5B MATH-500 (500x8): Share composition + pass@1 & bucket accuracies."""
    arms = ["Untrained", "boxed_nocode\n(Shao ctrl)", "code-neutral\n(Ours)", "Ground\nTruth"]
    pass1 = [41.0, 41.5, 54.9, 56.1]
    code_sh = np.array([53.5, 32.0, 64.3, 75.8])
    text_sh = np.array([27.0, 52.2, 33.9, 22.8])
    loop_sh = np.array([19.6, 15.8, 1.8, 1.4])
    code_acc = [48.9, 43.0, 51.4, 54.7]
    text_acc = [53.2, 50.1, 63.3, 63.2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.3), gridspec_kw={"width_ratios": [1.02, 1.18]})
    x = np.arange(len(arms))

    # Left: Stacked shares (Code / Finished Text / Loop)
    ax1.bar(x, code_sh, width=0.54, color=C_SOFT, label="Code")
    ax1.bar(x, text_sh, width=0.54, bottom=code_sh, color=C_NAVY, label="Finished Text")
    ax1.bar(x, loop_sh, width=0.54, bottom=code_sh + text_sh, color=C_ACCENT, label="Loop")
    for i in range(len(arms)):
        ax1.text(i, code_sh[i] / 2, f"{code_sh[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        ax1.text(i, code_sh[i] + text_sh[i] / 2, f"{text_sh[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        if loop_sh[i] >= 8:
            ax1.text(i, code_sh[i] + text_sh[i] + loop_sh[i] / 2, f"{loop_sh[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        else:
            ax1.text(i, 102.5, f"Loop {loop_sh[i]:.1f}%", ha="center", va="bottom", color=C_ACCENT, fontweight="bold", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=9.2)
    ax1.set_ylabel("Share of rollouts (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Rollout Composition (1.5B)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=9.2)
    ax1.grid(axis="y", alpha=0.22, linestyle="--")

    # Right: Accuracy bars (Overall pass@1, Code acc, Text acc)
    w = 0.25
    b1 = ax2.bar(x - w, pass1, width=w, color=C_DARK, label="Overall pass@1")
    b2 = ax2.bar(x, code_acc, width=w, color=C_SOFT, label="Code acc.")
    b3 = ax2.bar(x + w, text_acc, width=w, color=C_NAVY, label="Finished Text acc.")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, fontsize=9.2)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(30, 72)
    ax2.set_title("(b) Accuracy by Bucket (1.5B)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=9.2)
    ax2.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot1_15b_decomp.png")
    plt.close(fig)


def plot2_7b_contrast():
    """1.5B vs 7B side-by-side pass@1 and Loop share."""
    arms = ["Untrained", "boxed_nocode\n(Shao ctrl)", "code-neutral\n(Ours)", "Ground\nTruth"]
    p15 = [41.0, 41.5, 54.9, 56.1]
    p7b = [52.5, 41.6, 55.3, 62.4]
    lp15 = [19.6, 15.8, 1.8, 1.4]
    lp7b = [2.5, 9.4, 1.2, 0.3]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2), gridspec_kw={"width_ratios": [1.22, 0.95]})
    x = np.arange(len(arms))
    w = 0.35
    b1 = ax1.bar(x - w / 2, p15, width=w, color=C_SOFT, edgecolor="white", label="1.5B (19.6% base loops)")
    b2 = ax1.bar(x + w / 2, p7b, width=w, color=C_NAVY, edgecolor="white", label="7B (2.5% base loops)")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.8, color="#3A5F8A", fontweight="bold")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.8, color=C_DARK, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=9.0)
    ax1.set_ylabel("MATH-500 pass@1 (%)")
    ax1.set_ylim(30, 70)
    ax1.set_title("(a) pass@1: 1.5B vs. 7B")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.0)
    ax1.grid(axis="y", alpha=0.22, linestyle="--")

    b3 = ax2.bar(x - w / 2, lp15, width=w, color=C_ACCENT, edgecolor="white", label="1.5B Loops")
    b4 = ax2.bar(x + w / 2, lp7b, width=w, color=C_GRAY, edgecolor="white", label="7B Loops")
    for b in list(b3) + list(b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Untr.", "nocode", "neutral", "GT"], fontsize=9.2)
    ax2.set_ylabel("Loop Share (%)")
    ax2.set_ylim(0, 24)
    ax2.set_title("(b) Loop Share: 1.5B vs. 7B")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.0)
    ax2.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot2_7b_contrast.png")
    plt.close(fig)


def plot3_mlp_vs_attn():
    """Weight grafting: Untrained vs Attn-only vs MLP-only vs Full trained."""
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    models = ["Qwen2.5-Math-1.5B\n(code-neutral)", "Gemma-4-E2B-it\n(format reward)"]
    untr = [41.6, 14.0]
    attn = [49.0, 31.6]
    mlp = [53.2, 53.2]
    full = [55.3, 62.7]

    x = np.arange(len(models))
    w = 0.19
    bars_spec = [
        (-1.5, untr, C_GRAY, "Untrained"),
        (-0.5, attn, C_ACCENT, "Attention ΔW only"),
        (0.5, mlp, C_NAVY, "MLP ΔW only"),
        (1.5, full, C_DARK, "Full trained"),
    ]
    for off, vals, col, lbl in bars_spec:
        bs = ax.bar(x + off * w, vals, width=w, color=col, edgecolor="white", label=lbl)
        for idx, b in enumerate(bs):
            v = b.get_height()
            extra = ""
            if lbl == "MLP ΔW only":
                extra = "\n(85%)" if idx == 0 else "\n(80%)"
            elif lbl == "Attention ΔW only":
                extra = "\n(54%)" if idx == 0 else "\n(36%)"
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%{extra}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10.5)
    ax.set_ylabel("MATH-500 pass@1 (%)  [150 × 16]")
    ax.set_ylim(0, 74)
    ax.set_title("Weight Grafting: MLPs Recover 80–85% of Gain")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=9.0)
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot3_mlp_vs_attn.png")
    plt.close(fig)


def plot4_two_neurons():
    """Zero-training ablation of L24.#3508 & L27.#6519 on 50 loop-prone MATH-500 problems."""
    conds = ["Random-10\nControl", "Untrained\nBase", "2 Neurons Off\n(L24.#3508,\nL27.#6519)"]
    acc = [33.0, 34.0, 37.5]
    loop = [34.5, 35.0, 29.5]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.0))
    x = np.arange(len(conds))

    b1 = ax1.bar(x, acc, width=0.5, color=[C_GRAY, C_SOFT, C_NAVY], edgecolor="white")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(conds, fontsize=8.8)
    ax1.set_ylabel("pass@1 (%)")
    ax1.set_ylim(28, 41)
    ax1.set_title("(a) Accuracy (+3.5 pts)")
    ax1.grid(axis="y", alpha=0.22, linestyle="--")

    b2 = ax2.bar(x, loop, width=0.5, color=[C_GRAY, C_ACCENT, C_NAVY], edgecolor="white")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(conds, fontsize=8.8)
    ax2.set_ylabel("Loop Rate (%)")
    ax2.set_ylim(24, 39)
    ax2.set_title("(b) Loop Rate (−5.5 pts)")
    ax2.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot4_two_neurons.png")
    plt.close(fig)


def plot5_cross_family():
    """Cross-family sanity checks: Boxed-only vs Any-final-answer grading."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    g_lbls = ["Untrained", "Prompt\n(ask box)", "Format\nRL", "Ground\nTruth"]
    g_box = [14.3, 42.4, 62.7, 57.7]
    g_any = [41.8, 57.0, 64.4, 62.5]
    x = np.arange(len(g_lbls))
    w = 0.35
    b1 = ax1.bar(x - w / 2, g_box, width=w, color=C_NAVY, label="Boxed-only grading")
    b2 = ax1.bar(x + w / 2, g_any, width=w, color=C_SOFT, label="Any-final-answer grading")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_lbls, fontsize=9.0)
    ax1.set_ylabel("MATH-500 pass@1 (%)")
    ax1.set_ylim(0, 74)
    ax1.set_title("(a) Gemma-4-E2B-it (17% Base Boxed)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.0)
    ax1.grid(axis="y", alpha=0.22, linestyle="--")

    l_lbls = ["Llama-it\nUntr.", "Llama-it\nPrompt", "Llama-it\nFormat", "Llama-it\nGT", "Llama-Base\n(best)"]
    l_box = [31.1, 39.5, 42.8, 46.2, 3.8]
    l_any = [37.4, 40.4, 42.8, 46.2, 4.7]
    x2 = np.arange(len(l_lbls))
    b3 = ax2.bar(x2 - w / 2, l_box, width=w, color=C_NAVY, label="Boxed-only")
    b4 = ax2.bar(x2 + w / 2, l_any, width=w, color=C_SOFT, label="Any-final")
    for b in list(b3) + list(b4):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(l_lbls, fontsize=8.5)
    ax2.set_ylim(0, 56)
    ax2.set_title("(b) Llama-3.2-3B-Instruct & Base")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.0)
    ax2.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot5_cross_family.png")
    plt.close(fig)


def plot6_fair_eval():
    """Untrained template handicap + Shao template vs Fair Evaluation gains."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))

    models = ["Qwen-1.5B\n(150 probs)", "Qwen-7B\n(500 probs)"]
    chat = [41.6, 40.8]
    none = [52.5, 56.5]
    x = np.arange(len(models))
    w = 0.34
    b1 = ax1.bar(x - w / 2, chat, width=w, color=C_ACCENT, label="Chat template")
    b2 = ax1.bar(x + w / 2, none, width=w, color=C_NAVY, label="No template (raw)")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9.4, fontweight="bold")
    ax1.text(0.0, 59.5, "+10.9 pts", ha="center", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax1.text(1.0, 63.0, "+15.7 pts", ha="center", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.5)
    ax1.set_ylabel("Untrained pass@1 (%)")
    ax1.set_ylim(0, 69)
    ax1.set_title("(a) Untrained Models Prefer No Template")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.0)
    ax1.grid(axis="y", alpha=0.22, linestyle="--")

    cats = ["Random\n(Shao tmpl.)", "Random\n(Fair eval)", "Ground Truth\n(Fair eval)"]
    g15 = [5.45, 0.1, 10.0]
    g7b = [20.2, 5.5, 15.3]
    x2 = np.arange(len(cats))
    b3 = ax2.bar(x2 - w / 2, g15, width=w, color=C_SOFT, label="1.5B (Shao recipe)")
    b4 = ax2.bar(x2 + w / 2, g7b, width=w, color=C_NAVY, label="7B (Shao ckpts)")
    lbls_15 = ["+5.5\n(1.8, 9.1)", "+0.1", "+10.0"]
    for b, lb in zip(b3, lbls_15):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, lb, ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#3A5F8A")
    for b in b4:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"+{b.get_height():.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_DARK)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=9.0)
    ax2.set_ylabel("Gain vs. Untrained (pp)")
    ax2.set_ylim(0, 25)
    ax2.set_title("(b) Random Gains Collapse Under Fair Eval")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9.0)
    ax2.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot6_fair_eval.png")
    plt.close(fig)


def plot7_transfer_ratios():
    """7B Cross-template transfer ratios across 4 unseen templates + Mean."""
    templates = ["qwen-boxed\n(chat)", "sober\n(chat)", "none\n(raw)", "fs4\n(4-shot)", "Mean"]
    rand_r = [0.15, 0.58, 0.11, 0.20, 0.26]
    fmt_r = [0.55, 0.63, 0.19, 0.20, 0.39]
    gt_r = [0.69, 0.67, 0.28, 0.22, 0.47]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(templates))
    w = 0.25
    b1 = ax.bar(x - w, rand_r, width=w, color=C_ACCENT, label="Random (+0.201 on Shao)")
    b2 = ax.bar(x, fmt_r, width=w, color=C_SOFT, label="Format (+0.250 on Shao)")
    b3 = ax.bar(x + w, gt_r, width=w, color=C_NAVY, label="Ground Truth (+0.311 on Shao)")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    ax.axvline(3.5, color="#B0B8C1", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(templates, fontsize=9.5)
    ax.set_ylabel("Transfer Ratio")
    ax.set_ylim(0, 0.80)
    ax.set_title("7B Transfer Ratios: Random (0.26) < Format (0.39) < GT (0.47)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.8)
    ax.grid(axis="y", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot7_transfer_ratios.png")
    plt.close(fig)


def plot8_kl_context_ratio():
    """KL Context Ratio (log scale): 1.5B (12.3-21.8x) vs 7B (1.3-3.2x)."""
    labels = [
        "1.5B Random\n(seed 1)",
        "1.5B Random\n(seed 2)",
        "1.5B GT",
        "7B Random",
        "7B GT",
        "7B Format",
    ]
    ratios = [12.3, 17.6, 21.8, 1.3, 2.4, 3.2]
    cols = [C_ACCENT, C_ACCENT, C_ACCENT, C_NAVY, C_NAVY, C_NAVY]

    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    x = np.arange(len(labels))
    bars = ax.bar(x, ratios, width=0.52, color=cols, edgecolor="white")
    for b, v in zip(bars, ratios):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.09, f"{v:.1f}×", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, label="Ratio = 1 (acts equally everywhere)")
    ax.axvline(2.5, color="#B0B8C1", linestyle=":", linewidth=1.2)
    ax.text(1.0, 62.0, r"1.5B: Template-Bound" + "\n" + r"($\mathrm{KL}_{\mathrm{none}} \approx 7\times 10^{-5}$)", ha="center", va="top", fontsize=9.5, fontweight="bold", color=C_ACCENT)
    ax.text(4.0, 62.0, r"7B: Global Across Templates" + "\n" + r"($\mathrm{KL}_{\mathrm{none}} \approx 2.3\times 10^{-2}$)", ha="center", va="top", fontsize=9.5, fontweight="bold", color=C_NAVY)

    ax.set_yscale("log")
    ax.set_ylim(0.8, 78)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("KL Context Ratio (log scale)")
    ax.set_title("KL Context Ratio Under Identical Recipe: 1.5B vs. 7B")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=8.8)
    ax.grid(axis="y", which="both", alpha=0.22, linestyle="--")

    fig.tight_layout()
    fig.savefig(OUT / "plot8_kl_context_ratio.png")
    plt.close(fig)


if __name__ == "__main__":
    make_formulas()
    plot1_15b_decomp()
    plot2_7b_contrast()
    plot3_mlp_vs_attn()
    plot4_two_neurons()
    plot5_cross_family()
    plot6_fair_eval()
    plot7_transfer_ratios()
    plot8_kl_context_ratio()
    print("ALL_MINIMAL_PALETTE_ASSETS_DONE")
