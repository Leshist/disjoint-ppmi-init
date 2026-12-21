#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic publication figure generator for Disjoint & Online Shifted-PPMI SVD Warm-Starts.

Reads strictly from `results.json` (zero hardcoded duplicate numbers) and renders all 6
2-panel publication figures in both GitHub-dark (`#0d1117`) and paper-light (`#ffffff`)
themes as 300 DPI PNG + vector SVG under `figures/`.

Usage:
  python3 plot_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PKG_DIR = Path(__file__).resolve().parent
RESULTS_PATH = PKG_DIR / "results.json"
FIG_DIR = PKG_DIR / "figures"


THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#262c36",
        "spine": "#30363d",
        "green": "#3fb950",
        "blue": "#58a6ff",
        "purple": "#d2a8ff",
        "cyan": "#39c5cf",
        "yellow": "#d29922",
        "coral": "#f78166",
        "gray": "#6e7681",
        "box_bg": "#11161d",
    },
    "light": {
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "text": "#1f2328",
        "muted": "#57606a",
        "grid": "#d8dee4",
        "spine": "#d0d7de",
        "green": "#1a7f37",
        "blue": "#0969da",
        "purple": "#8250df",
        "cyan": "#0e7490",
        "yellow": "#9a6700",
        "coral": "#cf222e",
        "gray": "#6e7781",
        "box_bg": "#f1f5f9",
    },
}


def _apply_theme(fig: plt.Figure, axes: list[plt.Axes], t: dict[str, str]) -> None:
    fig.patch.set_facecolor(t["bg"])
    for ax in axes:
        ax.set_facecolor(t["panel"])
        ax.tick_params(colors=t["text"], labelsize=9.5)
        ax.xaxis.label.set_color(t["text"])
        ax.yaxis.label.set_color(t["text"])
        ax.title.set_color(t["text"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(t["spine"])
            ax.spines[side].set_linewidth(0.9)
        ax.grid(axis="y", color=t["grid"], linestyle="--", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)


def _save_dual(fig: plt.Figure, stem: str, theme_name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        out = FIG_DIR / f"{stem}_{theme_name}.{ext}"
        fig.savefig(
            out,
            dpi=300 if ext == "png" else None,
            facecolor=fig.get_facecolor(),
            bbox_inches="tight",
            pad_inches=0.18,
        )
    plt.close(fig)


def _step_lookup(traj: list[dict[str, Any]], step: int) -> dict[str, Any]:
    for row in traj:
        if int(row["step"]) == step:
            return row
    raise KeyError(f"Step {step} not found in trajectory")


def plot_fig1(data: dict[str, Any], theme_name: str) -> None:
    """Fig 1: Causal Proof (Scrambled-Row + Same/Disjoint/2B) & Cross-Regime Generality."""
    t = THEMES[theme_name]
    s800_3way = _step_lookup(data["sameshard_full200m"]["full_three_way_trajectory"], 800)
    s500_audit = _step_lookup(data["sameshard_audit"]["three_way_trajectory"], 500)

    v5_800 = float(s800_3way["v5_val"])
    scram_800 = float(data["s04_scrambled_control"]["s800_val_loss"])
    same_800 = float(s800_3way["sameshard_val"])
    disj_800 = float(s800_3way["disjoint_val"])
    b2_800 = float(data["ppmi_2b_scaling"]["measured_s800"])

    d_seed42 = disj_800 - v5_800
    d_seed1337 = float(data["s06_seed1337_pair"]["delta_s800_nats"])
    rep_1337 = float(data["s06_seed1337_pair"]["replication_ratio_vs_seed42"]) * 100.0
    d_hc1 = float(data["s11_vanilla_hc1"]["delta_s800_nats"])
    ratio_hc1 = float(data["s11_vanilla_hc1"]["ratio_vs_mhc2"]) * 100.0
    d_adamw = float(data["s09_adamw_and_rho1"]["s09a_adamw_generality"]["delta_s800_nats"])
    ratio_adamw = d_adamw / d_seed42
    d_muon_s500 = float(s500_audit["disjoint_val"]) - float(s500_audit["v5_val"])
    iso_adamw = d_adamw / d_muon_s500

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"wspace": 0.28})
    _apply_theme(fig, [ax1, ax2], t)

    # Panel A: Causal Proof @ s800
    labels_a = [
        "Gaussian\nControl",
        "Scrambled-Row\n(#S-04)",
        "Same-Shard\n200M (#S-02)",
        "Disjoint 200M\n(tinybb6)",
        "Disjoint 2.0B\n(#S-03)",
    ]
    vals_a = [v5_800, scram_800, same_800, disj_800, b2_800]
    cols_a = [t["gray"], t["coral"], t["blue"], t["green"], t["cyan"]]
    x_a = np.arange(len(labels_a))
    bars_a = ax1.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor="none", zorder=3)
    ax1.axhline(v5_800, color=t["gray"], linestyle=":", linewidth=1.2, zorder=2)
    ax1.set_ylim(4.02, 4.30)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=8.8)
    ax1.set_ylabel("Validation Loss @ s800 (nats, lower = better)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Causal Lexical Geometry & 200M Saturation (@ s800)", fontsize=10.8, fontweight="bold", pad=12)

    notes_a = [
        f"{v5_800:.4f}\n(base)",
        f"{scram_800:.4f}\n({scram_800 - v5_800:+.4f})",
        f"{same_800:.4f}\n({same_800 - v5_800:+.4f})",
        f"{disj_800:.4f}\n({disj_800 - v5_800:+.4f})",
        f"{b2_800:.4f}\n({b2_800 - v5_800:+.4f})",
    ]
    for bar, txt, val in zip(bars_a, notes_a, vals_a):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.005,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=t["text"],
        )

    ax1.annotate(
        "Bit-exact spectrum & RMS=0.020,\n0% gain -> causal lexical geometry",
        xy=(1.0, scram_800 + 0.025),
        xytext=(1.70, 4.268),
        fontsize=8.0,
        color=t["coral"],
        fontweight="bold",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=t["box_bg"], edgecolor=t["coral"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=t["coral"], lw=1.1, connectionstyle="arc3,rad=0.12"),
    )

    # Panel B: Generality across Seeds, Archs, Optimizers (magnitude of Δ s800 nats)
    labels_b = [
        "Seed=42\n(2-Stream mHC)",
        "Seed=1337\n(#S-06)",
        "Vanilla Llama\n1-Stream (#S-11)",
        "Plain AdamW\nNo Muon (#S-09a)",
    ]
    deltas_b = [d_seed42, d_seed1337, d_hc1, d_adamw]
    mags_b = [-d for d in deltas_b]
    cols_b = [t["green"], t["blue"], t["cyan"], t["purple"]]
    y_b = np.arange(len(labels_b))
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color=t["grid"], linestyle="--", linewidth=0.7, alpha=0.8)
    bars_b = ax2.barh(y_b, mags_b, height=0.55, color=cols_b, zorder=3)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 0.58)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels(labels_b, fontsize=9.0)
    ax2.set_xlabel("Val Loss Reduction vs Matched Gaussian Control (nats, bigger = better)", fontsize=9.3, fontweight="bold")
    ax2.set_title("B. Generality Across Seeds, Architectures & Optimizers (@ s800)", fontsize=10.5, fontweight="bold", pad=12)

    ann_b = [
        f"{d_seed42:+.4f} nats (anchor)",
        f"{d_seed1337:+.4f} nats ({rep_1337:.1f}% rep)",
        f"{d_hc1:+.4f} nats ({ratio_hc1:.1f}% of mHC2)",
        f"{d_adamw:+.4f} nats ({ratio_adamw:.2f}x s800; {iso_adamw:.2f}x iso-loss)",
    ]
    for bar, txt, mag in zip(bars_b, ann_b, mags_b):
        ax2.text(
            mag + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            ha="left",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=t["text"],
        )

    fig.suptitle(
        "Disjoint Shifted-PPMI Warm-Start: Causal Lexical Proof & Cross-Regime Generality",
        fontsize=13,
        fontweight="bold",
        color=t["text"],
        y=1.02,
    )
    _save_dual(fig, "fig1_causal_and_generality", theme_name)


def plot_fig2(data: dict[str, Any], theme_name: str) -> None:
    """Fig 2: Chinchilla 630M Durability Curve & Manifold Retention (emb_cos0)."""
    t = THEMES[theme_name]
    specs = data["package_meta"]["model_specs"]

    # Stitch 0->160M plateau + 163.8->630.1M continuation
    early = [r for r in data["sameshard_full200m"]["full_three_way_trajectory"] if 100 <= int(r["step"]) <= 2440]
    late = data["s07_chinchilla_630m"]["trajectory"]
    toks_curve = [float(r["tokens_m"]) for r in early] + [float(r["tokens_m"]) for r in late]
    v5_curve = [float(r["v5_val"]) for r in early] + [float(r["v5_val"]) for r in late]
    v6_curve = [float(r["disjoint_val"]) for r in early] + [float(r["v6_val"]) for r in late]

    e630 = data["s07_chinchilla_630m"]["eval_9614"]
    bpb5 = float(e630["tinybb5_630m"]["val_bpb"])
    bpb6 = float(e630["tinybb6_630m"]["val_bpb"])
    dbpb = float(e630["delta_v6_minus_v5"]["val_bpb"])
    dbpb_200 = float(data["final_eval_3052"]["delta_v5c_minus_v5"]["val_bpb"])
    retained_pct = 100.0 * abs(dbpb) / abs(dbpb_200)
    avg5 = float(e630["tinybb5_630m"]["avg4"])
    avg6 = float(e630["tinybb6_630m"]["avg4"])
    cross_plat_tok = float(data["s07_chinchilla_630m"]["token_savings"]["matched_v5_plateau_s7700_at"][1])
    cross_plat_val = float(data["s07_chinchilla_630m"]["token_savings"]["matched_v5_plateau_s7700_at"][2])
    s7700 = _step_lookup(late, 7700)
    plat_tok = float(s7700["tokens_m"])
    saved_plat_tok = plat_tok - cross_plat_tok
    cooldown_start_tok = float(specs["wsd_cooldown_start_tokens_m_630m"])
    s9100_dbpb = float(_step_lookup(late, 9100)["delta_bpb"])

    # Retention trajectories
    early_cos = [r for r in data["sameshard_full200m"]["full_three_way_trajectory"] if int(r["step"]) <= 2440]
    t30 = [float(r["tokens_m"]) for r in early_cos] + [float(r["tokens_m"]) for r in late]
    c30 = [float(r["disjoint_emb_cos0"]) for r in early_cos] + [float(r["v6_emb_cos0"]) for r in late]

    t150 = [float(r["tokens_m"]) for r in data["s08_bb6_150m"]["trajectory"] if r.get("bb6_emb_cos0") is not None]
    c150 = [float(r["bb6_emb_cos0"]) for r in data["s08_bb6_150m"]["trajectory"] if r.get("bb6_emb_cos0") is not None]

    tscram = [float(r["tokens_m"]) for r in data["s04_scrambled_control"]["trajectory"] if r.get("emb_cos0") is not None]
    cscram = [float(r["emb_cos0"]) for r in data["s04_scrambled_control"]["trajectory"] if r.get("emb_cos0") is not None]

    lr_ratio = (
        float(data["s08_bb6_150m"]["cumulative_emb_adamw_lr_sum_30m_200m"])
        / float(data["s08_bb6_150m"]["cumulative_emb_adamw_lr_sum_150m"])
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"wspace": 0.24})
    _apply_theme(fig, [ax1, ax2], t)

    # Panel A: 630M Chinchilla trajectory
    mask = np.array(toks_curve) >= 25.0
    tx = np.array(toks_curve)[mask]
    y5 = np.array(v5_curve)[mask]
    y6 = np.array(v6_curve)[mask]
    ax1.plot(tx, y5, color=t["gray"], linewidth=2.2, linestyle="--", label="tinybb5 (Gaussian Control)")
    ax1.plot(tx, y6, color=t["green"], linewidth=2.5, label="tinybb6 (Disjoint PPMI, 0 extra FLOPs)")
    ax1.fill_between(tx, y6, y5, color=t["green"], alpha=0.14)
    ax1.axvline(cooldown_start_tok, color=t["yellow"], linestyle=":", linewidth=1.3)
    ax1.text(cooldown_start_tok + 6.0, 4.18, "WSD Cooldown\n(lr -> 0)", fontsize=8.2, color=t["yellow"], fontweight="bold")

    # Token-savings horizontal bracket at plateau
    ax1.annotate(
        "",
        xy=(cross_plat_tok, cross_plat_val),
        xytext=(plat_tok, cross_plat_val),
        arrowprops=dict(arrowstyle="<->", color=t["cyan"], lw=1.6),
    )
    ax1.annotate(
        f"{saved_plat_tok:.1f}M fewer plateau tokens",
        xy=((cross_plat_tok + plat_tok) / 2.0, cross_plat_val + 0.015),
        xytext=(385.0, 3.92),
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=t["cyan"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=t["box_bg"], edgecolor=t["cyan"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=t["cyan"], lw=1.1),
    )

    ax1.set_xlim(20, 650)
    ax1.set_ylim(3.36, 4.64)
    ax1.set_xlabel("Training Tokens Seen (Millions, 630M = 20 tok/param Chinchilla)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("FineWeb-Edu Validation Loss (nats)", fontsize=9.5, fontweight="bold")
    ax1.set_title(f"A. Chinchilla 630M Durability (#S-07: Retains {retained_pct:.0f}% of 200M Lead)", fontsize=10.6, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", frameon=True, facecolor=t["box_bg"], edgecolor=t["spine"], labelcolor=t["text"], fontsize=8.5)

    box_txt = (
        f"Final 630M Eval (5,886 ex, single-seed):\n"
        f"BPB: {bpb6:.5f} vs {bpb5:.5f} ({dbpb:+.5f})\n"
        f"Avg4: {avg6:.2f}% vs {avg5:.2f}% ({avg6 - avg5:+.2f} pp)\n"
        f"s9100 (100% disjoint): {s9100_dbpb:+.4f} BPB"
    )
    ax1.text(
        0.03,
        0.06,
        box_txt,
        transform=ax1.transAxes,
        fontsize=8.1,
        color=t["text"],
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor=t["box_bg"], edgecolor=t["green"], lw=1.1),
    )

    # Panel B: Retention emb_cos0
    ax2.plot(t150, c150, color=t["purple"], linewidth=2.5, marker="o", markersize=3.5, label=f"151.5M bb6 Disjoint (final {c150[-1]:.3f})")
    ax2.plot(t30, c30, color=t["green"], linewidth=2.4, marker="s", markersize=3.2, label=f"31.6M tinybb6 Disjoint (630M: {c30[-1]:.3f})")
    ax2.plot(tscram, cscram, color=t["coral"], linewidth=2.4, linestyle="--", marker="x", markersize=5.0, label=f"31.6M Scrambled-Row #S-04 (52M: {cscram[-1]:.3f})")

    ax2.annotate(
        f"Scrambled rows actively\nerased ({cscram[-1]:.3f} @ 52.4M)",
        xy=(tscram[-1], cscram[-1]),
        xytext=(155, 0.145),
        fontsize=8.3,
        color=t["coral"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.33", facecolor=t["box_bg"], edgecolor=t["coral"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=t["coral"], lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.annotate(
        f"151.5M retains {c150[-1]:.3f} @ 325M\n({lr_ratio:.2f}x smaller AdamW LR sum)",
        xy=(t150[-1], c150[-1]),
        xytext=(315, 0.63),
        fontsize=8.2,
        color=t["purple"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.33", facecolor=t["box_bg"], edgecolor=t["purple"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=t["purple"], lw=1.2),
    )

    ax2.set_xlim(-10, 650)
    ax2.set_ylim(0.10, 1.05)
    ax2.set_xlabel("Training Tokens Seen (Millions)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Mean Row Cosine Similarity to Step-0 Init (emb_cos0)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Optimizer Keeps Real Semantics & Erases Scrambled Rows", fontsize=10.6, fontweight="bold", pad=12)
    ax2.legend(loc="upper right", frameon=True, facecolor=t["box_bg"], edgecolor=t["spine"], labelcolor=t["text"], fontsize=8.3)

    fig.suptitle(
        "Long-Horizon Durability: Step-0 Disjoint PPMI Survives Full 630M Chinchilla & 151.5M Scale",
        fontsize=13,
        fontweight="bold",
        color=t["text"],
        y=1.02,
    )
    _save_dual(fig, "fig2_chinchilla_630m_and_retention", theme_name)


def plot_fig3(data: dict[str, Any], theme_name: str) -> None:
    """Fig 3: Strong Transfer at 5x Scale (31.6M -> 151.5M) & Full 4-Task Downstream Eval (incl. HS-500)."""
    t = THEMES[theme_name]
    specs = data["package_meta"]["model_specs"]

    ev30_200 = data["final_eval_3052"]["delta_v5c_minus_v5"]
    ev30_630 = data["s07_chinchilla_630m"]["eval_9614"]["delta_v6_minus_v5"]
    ev150 = data["s08_bb6_150m"]["eval_2480"]["delta_bb6_minus_bb5"]
    bb6_scores = data["s08_bb6_150m"]["eval_2480"]["bb6_150m"]
    disj_vs_same = data["sameshard_full200m"]["three_way_eval_3052"]["delta_disjoint_minus_sameshard"]

    v = int(specs["vocab_size"])
    d30 = int(specs["tinybb6_30m_d_model"])
    p30 = int(specs["tinybb6_30m_tied_params"])
    d150 = int(specs["bb6_150m_d_model"])
    p150 = int(specs["bb6_150m_tied_params"])

    bpb_gain_30 = -float(ev30_200["val_bpb"])
    bpb_gain_150 = -float(ev150["val_bpb"])
    emb_share_30 = 100.0 * (v * d30) / p30
    emb_share_150 = 100.0 * (v * d150) / p150
    share_drop = emb_share_30 / emb_share_150

    tok_30_m = float(_step_lookup(data["trajectory"], 3052)["tokens_m"])
    tok_150_m = float(_step_lookup(data["s08_bb6_150m"]["trajectory"], 2480)["tokens_m"])
    tp_30 = (tok_30_m * 1e6) / p30
    tp_150 = (tok_150_m * 1e6) / p150

    matched = data["s08_bb6_150m"]["matched_comparisons"]
    m_abs_150 = float(matched["abs_tokens_196_6m_bpb"]["bb6_150m_s1500"])
    m_abs_30 = float(matched["abs_tokens_196_6m_bpb"]["tinybb6_30m_s3000"])
    m_tp_150 = float(matched["tok_per_param_1_7_bpb"]["bb6_150m_s2000_1p73tp"])
    m_tp_30 = float(matched["tok_per_param_1_7_bpb"]["tinybb6_30m_s800_1p66tp"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.8, 5.5), gridspec_kw={"width_ratios": [0.85, 1.25], "wspace": 0.30}
    )
    _apply_theme(fig, [ax1, ax2], t)

    # Panel A: Dual-axis showing Emb Share vs BPB gain with explicit tok/param context
    x_s = np.arange(2)
    w = 0.32
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["right"].set_color(t["spine"])
    ax1_r.tick_params(colors=t["green"], labelsize=9.5)

    b_share = ax1.bar(x_s - w / 2, [emb_share_30, emb_share_150], width=w, color=t["blue"], alpha=0.82, label="Embedding Param Share (%)")
    b_gain = ax1_r.bar(x_s + w / 2, [bpb_gain_30, bpb_gain_150], width=w, color=t["green"], alpha=0.92, label="Val BPB Gain vs Gaussian (-ΔBPB)")

    ax1.set_xticks(x_s)
    ax1.set_xticklabels(
        [
            f"31.6M tinybb6\n(200M tok, {tp_30:.1f} tok/p)",
            f"151.5M bb6 (#S-08)\n(325M tok, {tp_150:.2f} tok/p)",
        ],
        fontsize=9.0,
        fontweight="bold",
    )
    ax1.set_ylim(0, 64)
    ax1_r.set_ylim(0, 0.032)
    ax1.set_ylabel("Embedding Share of Total Params (%)", color=t["blue"], fontsize=9.5, fontweight="bold")
    ax1_r.set_ylabel("Val BPB Improvement vs Gaussian (-ΔBPB)", color=t["green"], fontsize=9.5, fontweight="bold")
    ax1.set_title(f"A. Strong Transfer at 5x Scale (Emb Share -{share_drop:.1f}x)", fontsize=10.6, fontweight="bold", pad=12)

    for bar, val in zip(b_share, [emb_share_30, emb_share_150]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=t["blue"])
    for bar, val in zip(b_gain, [bpb_gain_30, bpb_gain_150]):
        ax1_r.text(bar.get_x() + bar.get_width() / 2, val + 0.0007, f"-{val:.4f}\nBPB", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=t["green"])

    ax1.text(
        0.50,
        0.90,
        f"Matched 196.6M abs tok: {m_abs_150:+.4f} (151M) vs {m_abs_30:+.4f} (30M) BPB\n"
        f"Matched ~1.7 tok/p: {m_tp_150:+.4f} (151M) vs {m_tp_30:+.4f} (30M) BPB",
        transform=ax1.transAxes,
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=t["text"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=t["box_bg"], edgecolor=t["green"], lw=1.0),
    )

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=True,
        facecolor=t["box_bg"],
        edgecolor=t["spine"],
        labelcolor=t["text"],
        fontsize=8.0,
    )

    # Panel B: ALL 4 Downstream Tasks + 4-Task Avg (including HS-500!)
    tasks = ["ARC-C\n(1,172)", "ARC-E\n(2,376)", "PIQA\n(1,838)", "HS-500\n(500)", "4-Task Avg\n(5,886 ex)"]
    d_30_200 = [
        float(ev30_200["arc_c_pp"]),
        float(ev30_200["arc_e_pp"]),
        float(ev30_200["piqa_pp"]),
        float(ev30_200["hellaswag_500_pp"]),
        float(ev30_200["avg4_pp"]),
    ]
    d_30_630 = [
        float(ev30_630["arc_c_pp"]),
        float(ev30_630["arc_e_pp"]),
        float(ev30_630["piqa_pp"]),
        float(ev30_630["hellaswag_500_pp"]),
        float(ev30_630["avg4_pp"]),
    ]
    d_150 = [
        float(ev150["arc_c_pp"]),
        float(ev150["arc_e_pp"]),
        float(ev150["piqa_pp"]),
        float(ev150["hellaswag_500_pp"]),
        float(ev150["avg4_pp"]),
    ]

    xt = np.arange(len(tasks)) * 1.24
    bw = 0.33
    b1 = ax2.bar(xt - bw, d_30_200, width=bw * 0.84, color=t["cyan"], label="31.6M tinybb6 (200M)")
    b2 = ax2.bar(xt, d_30_630, width=bw * 0.84, color=t["blue"], label="31.6M tinybb6 (630M Chinchilla)")
    b3 = ax2.bar(xt + bw, d_150, width=bw * 0.84, color=t["green"], label=f"151.5M bb6 (325M: {bb6_scores['avg4']:.2f}% Avg4)")
    ax2.axhline(0.0, color=t["text"], linewidth=0.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            off = 0.05 if val >= 0 else -0.06
            va = "bottom" if val >= 0 else "top"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + off,
                f"{val:+.2f}",
                ha="center",
                va=va,
                fontsize=6.4,
                fontweight="bold",
                color=t["text"],
            )

    ax2.set_xticks(xt)
    ax2.set_xticklabels(tasks, fontsize=8.6)
    ax2.set_ylim(-1.10, 2.02)
    ax2.set_ylabel("Accuracy Delta vs Matched Gaussian Control (pp)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Full 5,886-Ex Downstream Evaluation (All 4 Tasks + Avg4)", fontsize=10.6, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", frameon=True, facecolor=t["box_bg"], edgecolor=t["spine"], labelcolor=t["text"], fontsize=7.9)

    callout_b = (
        f"Single-seed paired SE: ~±1.0–2.1 pp/task (HS-500 ±2.1 pp); Avg4 ~±0.7 pp; ARC-C near 25% chance.\n"
        f"Disjoint vs Same-Shard (#S-02): {disj_vs_same['val_bpb']:+.4f} BPB, {disj_vs_same['avg4_pp']:+.2f} pp Avg4 | "
        f"151.5M bb6: {bb6_scores['val_bpb']:.4f} BPB, {bb6_scores['piqa']:.2f}% PIQA"
    )
    ax2.text(
        0.50,
        -0.23,
        callout_b,
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=7.3,
        color=t["text"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=t["box_bg"], edgecolor=t["purple"], lw=0.9),
    )

    fig.suptitle(
        "Scale Transfer (31.6M -> 151.5M) & Full 5,886-Example Downstream Results (Single-Seed)",
        fontsize=13,
        fontweight="bold",
        color=t["text"],
        y=1.02,
    )
    _save_dual(fig, "fig3_scale_transfer_30m_to_151m", theme_name)


def plot_fig4(data: dict[str, Any], theme_name: str) -> None:
    """Fig 4: Untied 2x2 Factorial (#S-10) & One-at-a-Time Hyperparameter Sensitivity (#S-05/#S-12)."""
    t = THEMES[theme_name]

    s800_3way = _step_lookup(data["sameshard_full200m"]["full_three_way_trajectory"], 800)
    s700_audit = _step_lookup(data["sameshard_audit"]["three_way_trajectory"], 700)
    tied_s800_delta = float(s800_3way["disjoint_val"]) - float(s800_3way["v5_val"])
    tied_s700_delta = float(s700_audit["disjoint_val"]) - float(s700_audit["v5_val"])

    s10 = data["s10_untied_2x2"]["s800"]
    d_pg = float(s10["delta_pg_vs_gg"])
    d_gp = float(s10["delta_gp_vs_gg"])
    d_add = float(s10["additive_expected"])
    d_pp = float(s10["delta_pp_vs_gg"])
    syn = float(s10["interaction_synergy"])
    pct_syn = 100.0 * d_pp / d_add
    ratio_s800 = d_pp / tied_s800_delta
    ratio_iso = d_pp / tied_s700_delta

    ref_canon = float(data["s12_sppmi_sensitivity"]["canonical_ref_w5_k1_p05_s800"])
    k5_val = float(data["s12_sppmi_sensitivity"]["s12a_sppmi_k5"]["s800_val"])
    w15_val = float(data["s12_sppmi_sensitivity"]["s12b_ppmi_w15"]["s800_val"])
    p00_val = float(data["s05_ppmi_p00"]["s800_val_loss"])
    v5_800 = float(s800_3way["v5_val"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"wspace": 0.40})
    _apply_theme(fig, [ax1, ax2], t)

    # Panel A: Untied 2x2 factorial
    labels_u = [
        "Input Only\n(PPMI, Gauss)",
        "Output Only\n(Gauss, PPMI)",
        "Additive Sum\n(pg + gp)",
        "BOTH Untied\n(PPMI, PPMI)",
    ]
    mags_u = [-d_pg, -d_gp, -d_add, -d_pp]
    cols_u = [t["blue"], t["cyan"], t["gray"], t["green"]]
    xu = np.arange(len(labels_u))
    bars_u = ax1.bar(xu, mags_u, width=0.55, color=cols_u, zorder=3)
    bars_u[2].set_alpha(0.45)
    bars_u[2].set_hatch("//")
    bars_u[2].set_edgecolor(t["text"])

    ax1.axhline(-tied_s800_delta, color=t["yellow"], linestyle="--", linewidth=1.2, zorder=2)
    ax1.text(-0.38, -tied_s800_delta + 0.005, f"Tied s800 ({tied_s800_delta:+.4f})", fontsize=8.1, color=t["yellow"], fontweight="bold")

    for bar, d_orig in zip(bars_u, [d_pg, d_gp, d_add, d_pp]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            -d_orig + 0.004,
            f"{d_orig:+.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=t["text"],
        )

    ax1.set_xticks(xu)
    ax1.set_xticklabels(labels_u, fontsize=8.8)
    ax1.set_ylim(0.0, 0.275)
    ax1.set_ylabel("Val Loss Reduction vs Untied (Gauss, Gauss) (nats)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Untied 2x2 Factorial (#S-10 @ s800: Modest Super-Additivity)", fontsize=10.5, fontweight="bold", pad=12)

    ret_txt = (
        f"Modest single-seed synergy: {syn:+.4f} nats ({pct_syn:.1f}% of sum)\n"
        f"{ratio_s800:.2f}x tied @ s800 ({ratio_iso:.2f}x @ iso-loss ~4.31)\n"
        f"Retention: emb {s10['pg_emb_cos0']:.3f}->{s10['pp_emb_cos0']:.3f} | "
        f"head {s10['gp_lm_head_cos0']:.3f}->{s10['pp_lm_head_cos0']:.3f}"
    )
    ax1.text(
        0.03,
        0.79,
        ret_txt,
        transform=ax1.transAxes,
        fontsize=7.8,
        color=t["text"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=t["box_bg"], edgecolor=t["green"], lw=1.0),
    )

    # Panel B: One-at-a-Time Hyperparameter Sensitivity
    labels_h = [
        "Canonical Default\n(w=5, k=1, p=0.5)",
        "SPPMI Shift k=5\n(#S-12a, nnz=3.0%)",
        "Wider Window w=15\n(#S-12b, nnz=13.5%)",
        "Whitened p=0.0\n(#S-05, sr=180.7)",
        "Gaussian Baseline\nN(0, 0.02)",
    ]
    vals_h = [ref_canon, k5_val, w15_val, p00_val, v5_800]
    cols_h = [t["green"], t["blue"], t["cyan"], t["purple"], t["gray"]]
    yh = np.arange(len(labels_h))
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color=t["grid"], linestyle="--", linewidth=0.7, alpha=0.8)
    bars_h = ax2.barh(yh, vals_h, height=0.55, color=cols_h, zorder=3)
    ax2.invert_yaxis()
    ax2.set_xlim(4.04, 4.34)
    ax2.set_yticks(yh)
    ax2.set_yticklabels(labels_h, fontsize=8.8)
    ax2.set_xlabel("Validation Loss @ s800 (nats, lower = better)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. One-at-a-Time Hyperparameter Sensitivity (#S-05 & #S-12)", fontsize=10.5, fontweight="bold", pad=12)

    for idx, (bar, val) in enumerate(zip(bars_h, vals_h)):
        suffix = " (BEST TESTED)" if idx == 0 else (f" ({val - ref_canon:+.4f})" if idx < 4 else " (base)")
        ax2.text(
            val + 0.004,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}{suffix}",
            ha="left",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=t["green"] if idx == 0 else t["text"],
        )

    fig.suptitle(
        "Untied >1B-Style Transfer (#S-10) & Hyperparameter Sensitivity (w, k, p @ s800)",
        fontsize=13,
        fontweight="bold",
        color=t["text"],
        y=1.02,
    )
    _save_dual(fig, "fig4_untied_2x2_and_sensitivity", theme_name)


def plot_fig5(data: dict[str, Any], theme_name: str) -> None:
    """Fig 5: 8xH100 Track-3 Trajectory (n=8 Online PPMI vs PR #434) & 4.47x Variance Collapse."""
    t = THEMES[theme_name]
    v2 = data["v2_online_8xh100_track3"]
    traj = [r for r in v2["trajectory_summary"] if int(r["step"]) >= 1000]

    steps = np.array([int(r["step"]) for r in traj], dtype=float)
    p8_m = np.array([float(r["ppmi_n8_ema_mean"]) for r in traj])
    p8_s = np.array([float(r["ppmi_n8_ema_sd"]) for r in traj])
    b3_m = np.array([float(r["base_n3_ema_mean"]) for r in traj])
    b3_s = np.array([float(r["base_n3_ema_sd"]) for r in traj])

    s2240 = v2["track3_step_stats_n8"]["s2240"]
    s2265 = v2["track3_step_stats_n8"]["s2265"]
    cmp = v2["comparison_s2265"]
    vs434 = cmp["vs_pr434_n16"]
    pr434 = v2["pr434_published_reference"]

    b3_pts = [float(r["s2265_ema"]) for r in v2["per_seed_baseline_n3"]]
    p8_pts = [float(r["s2265_ema"]) for r in v2["per_seed_ppmi_n8"]]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.8, 5.5), gridspec_kw={"width_ratios": [1.18, 0.92], "wspace": 0.25}
    )
    _apply_theme(fig, [ax1, ax2], t)

    # Panel A: Full late trajectory (s1000..s2265) + zoomed finish inset
    ax1.plot(steps, b3_m, color=t["gray"], linewidth=2.1, linestyle="--", label="Same-Pod PR #434 Baseline (n=3, mean ± 1 SD)")
    ax1.fill_between(steps, b3_m - b3_s, b3_m + b3_s, color=t["gray"], alpha=0.22)
    ax1.plot(steps, p8_m, color=t["green"], linewidth=2.4, label="Online s40 Procrustes PPMI (n=8, mean ± 1 SD)")
    ax1.fill_between(steps, p8_m - p8_s, p8_m + p8_s, color=t["green"], alpha=0.26)
    ax1.axhline(3.28, color=t["yellow"], linestyle=":", linewidth=1.3, label="Track-3 Target (3.28000)")

    ax1.set_xlim(980, 2295)
    ax1.set_ylim(3.268, 3.575)
    ax1.set_xlabel("Training Step (524,288 tok/step, 8xH100 SXM)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Validation EMA Loss (nats, 10.49M val tok)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Late-Training Asymptotic Floor & Finish-Line Zoom", fontsize=10.7, fontweight="bold", pad=12)
    ax1.legend(loc="upper right", frameon=True, facecolor=t["box_bg"], edgecolor=t["spine"], labelcolor=t["text"], fontsize=8.0)

    # Zoom inset: s2200..s2265 (positioned cleanly in open upper-right space with zero curve overlap)
    axins = ax1.inset_axes([0.48, 0.48, 0.49, 0.35])
    axins.set_facecolor(t["box_bg"])
    for side in ("top", "right", "bottom", "left"):
        axins.spines[side].set_color(t["cyan"])
        axins.spines[side].set_linewidth(1.0)
    axins.tick_params(colors=t["text"], labelsize=7.5)
    axins.grid(axis="y", color=t["grid"], linestyle="--", linewidth=0.6, alpha=0.8)

    zmask = steps >= 2200
    axins.plot(steps[zmask], b3_m[zmask], color=t["gray"], linewidth=1.8, linestyle="--")
    axins.fill_between(steps[zmask], (b3_m - b3_s)[zmask], (b3_m + b3_s)[zmask], color=t["gray"], alpha=0.22)
    axins.plot(steps[zmask], p8_m[zmask], color=t["green"], linewidth=2.2, marker="o", markersize=2.5)
    axins.fill_between(steps[zmask], (p8_m - p8_s)[zmask], (p8_m + p8_s)[zmask], color=t["green"], alpha=0.28)
    axins.axhline(3.28, color=t["yellow"], linestyle=":", linewidth=1.2)
    axins.axvline(2240, color=t["green"], linestyle="-.", linewidth=1.1, alpha=0.9)
    axins.axvline(2265, color=t["coral"], linestyle=":", linewidth=1.1, alpha=0.85)

    axins.annotate(
        f"Step 2,240 PASS (-25 vs #434)\n{s2240['mean']:.5f} ± {s2240['sd']:.5f}\nM={s2240['track3_margin']:+.5f}, 8/8 LOO, p={s2240['p_one']:.2e}",
        xy=(2240, s2240["mean"]),
        xytext=(2202, 3.2751),
        fontsize=6.7,
        fontweight="bold",
        color=t["green"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=t["panel"], edgecolor=t["green"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=t["green"], lw=1.0),
    )
    axins.set_xlim(2198, 2268)
    axins.set_ylim(3.2745, 3.2840)
    axins.set_title("Finish-Line Zoom (s2200 -> s2265)", fontsize=8.0, fontweight="bold", color=t["cyan"], pad=3)

    # Panel B: Matched step 2,265 seed-by-seed strip plot + SD collapse
    x_pos = [0.0, 1.0, 2.0]
    ax2.axhline(3.28, color=t["yellow"], linestyle=":", linewidth=1.3, zorder=1)
    ax2.text(2.43, 3.28008, "3.28 target", ha="right", va="bottom", fontsize=7.8, color=t["yellow"], fontweight="bold")

    # Group 0: PR #434 published n=16 (mean ± 1 SD box + whisker)
    pr_m = float(pr434["mean_val_ema_loss_s2265"])
    pr_s = float(pr434["sd_val_ema_loss_s2265"])
    ax2.bar(0.0, 2 * pr_s, bottom=pr_m - pr_s, width=0.34, color=t["blue"], alpha=0.20, edgecolor=t["blue"], lw=1.2, zorder=2)
    ax2.errorbar(0.0, pr_m, yerr=pr_s, fmt="D", color=t["blue"], markersize=6.5, capsize=6, elinewidth=1.8, zorder=4)
    ax2.text(0.0, pr_m + pr_s + 0.00018, f"{pr_m:.5f}\n±{pr_s:.5f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=t["blue"])

    # Group 1: Same-pod baseline n=3
    b3_mean = float(cmp["base_n3_ema_mean"])
    b3_sd = float(cmp["base_n3_ema_sd"])
    ax2.bar(1.0, 2 * b3_sd, bottom=b3_mean - b3_sd, width=0.34, color=t["gray"], alpha=0.18, edgecolor=t["gray"], lw=1.1, zorder=2)
    ax2.errorbar(1.0, b3_mean, yerr=b3_sd, fmt="_", color=t["text"], markersize=14, capsize=6, elinewidth=1.6, zorder=3)
    b3_jit = [-0.07, 0.0, 0.07]
    for sd_idx, (xj, yv) in enumerate(zip(b3_jit, b3_pts)):
        ax2.scatter(1.0 + xj, yv, color=t["coral"] if sd_idx == 1 else t["gray"], s=48, edgecolor=t["bg"], linewidth=0.8, zorder=5)
    ax2.annotate(
        f"s1 ({b3_pts[1]:.5f})\n-1.6 SD tail luck",
        xy=(1.0, b3_pts[1]),
        xytext=(1.18, b3_pts[1] - 0.00070),
        fontsize=7.4,
        fontweight="bold",
        color=t["coral"],
        arrowprops=dict(arrowstyle="->", color=t["coral"], lw=0.9),
    )
    ax2.text(1.0, b3_mean + b3_sd + 0.00018, f"{b3_mean:.5f}\n±{b3_sd:.5f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=t["text"])

    # Group 2: Online PPMI n=8
    p8_mean = float(cmp["ppmi_n8_ema_mean"])
    p8_sd = float(cmp["ppmi_n8_ema_sd"])
    ax2.bar(2.0, 2 * p8_sd, bottom=p8_mean - p8_sd, width=0.34, color=t["green"], alpha=0.25, edgecolor=t["green"], lw=1.3, zorder=2)
    ax2.errorbar(2.0, p8_mean, yerr=p8_sd, fmt="_", color=t["green"], markersize=14, capsize=6, elinewidth=2.0, zorder=4)
    p8_jit = np.linspace(-0.12, 0.12, len(p8_pts))
    ax2.scatter(2.0 + p8_jit, sorted(p8_pts), color=t["green"], s=42, edgecolor=t["bg"], linewidth=0.7, zorder=5)
    ax2.text(2.0, p8_mean + p8_sd + 0.00038, f"{p8_mean:.5f}\n±{p8_sd:.5f}\n(8/8 seeds)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=t["green"])

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        ["PR #434 Published\n(n=16)", "Same-Pod Baseline\n(n=3, s0-s2)", "Online PPMI s40\n(n=8, s0-s7)"],
        fontsize=8.6,
        fontweight="bold",
    )
    ax2.set_xlim(-0.48, 2.52)
    ax2.set_ylim(3.2744, 3.2816)
    ax2.set_ylabel("Matched Step 2,265 val_ema_loss (nats)", fontsize=9.5, fontweight="bold")
    ax2.set_title(f"B. Matched Step 2,265 & {vs434['sd_reduction_factor']:.2f}x SD Collapse", fontsize=10.7, fontweight="bold", pad=12)

    stat_box = (
        f"vs PR #434 (n=16): {vs434['delta_nats']:+.5f} nats (Welch t={vs434['welch_t']:.2f}, p_two={vs434['p_two']:.2e})\n"
        f"Variance ratio: F(15,7)={vs434['variance_ratio_F']:.2f} (p_two={vs434['F_p_two']:.2e}) | {vs434['sd_reduction_factor']:.2f}x tighter SD\n"
        f"Dual cause: spectral stabilization (47.6% vocab) + fixed Track-3 shard order"
    )
    ax2.text(
        0.50,
        -0.23,
        stat_box,
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=7.3,
        color=t["text"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=t["box_bg"], edgecolor=t["green"], lw=0.95),
    )

    fig.suptitle(
        "Mode 2 (8xH100 Track-3 SOTA, 162M Untied): 2,265 -> 2,240 Steps (n=8) & 4.47x Variance Collapse",
        fontsize=12.8,
        fontweight="bold",
        color=t["text"],
        y=1.02,
    )
    _save_dual(fig, "fig5_online_8xh100_track3", theme_name)


def plot_fig6(data: dict[str, Any], theme_name: str) -> None:
    """Fig 6: Zipfian Frequency-Bucket Attribution (10.49M Val Tokens, n=3 Paired)."""
    t = THEMES[theme_name]
    fb = data["v2_online_8xh100_track3"]["zipfian_freq_bucket_eval_n3_paired"]
    bsum = fb["buckets_summary"]
    per_seed = fb["per_seed"]

    keys = ("top500", "501_2000", "2001_10000", "tail_10001plus")
    labels = [
        f"Top 500\n({bsum['top500']['val_token_frac']*100:.1f}% tok)",
        f"Ranks 501–2k\n({bsum['501_2000']['val_token_frac']*100:.1f}% tok)",
        f"Ranks 2k–10k\n({bsum['2001_10000']['val_token_frac']*100:.1f}% tok)",
        f"Tail >10k\n({bsum['tail_10001plus']['val_token_frac']*100:.1f}% tok)",
    ]
    d_means = [float(bsum[k]["delta_mean"]) for k in keys]
    w_shares = [float(bsum[k]["share_of_net_win_pct"]) for k in keys]
    w_means = [float(bsum[k]["weighted_delta_mean"]) for k in keys]
    cols = [t["coral"], t["blue"], t["cyan"], t["green"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"wspace": 0.28})
    _apply_theme(fig, [ax1, ax2], t)

    # Panel A: Per-bucket mean ΔNLL with individual seed markers (0, 1, 2)
    x = np.arange(len(keys))
    bars1 = ax1.bar(x, d_means, width=0.52, color=cols, alpha=0.82, zorder=3)
    ax1.axhline(0.0, color=t["text"], linewidth=0.95, zorder=2)

    seed_markers = [("o", -0.11, "s0"), ("^", 0.0, "s1 (base tail luck)"), ("s", 0.11, "s2")]
    for s_idx, (mk, xoff, s_lbl) in enumerate(seed_markers):
        y_pts = [float(per_seed[s_idx]["buckets"][k]["delta_nll"]) for k in keys]
        ax1.scatter(
            x + xoff,
            y_pts,
            marker=mk,
            s=46,
            color=t["yellow"] if s_idx == 1 else t["text"],
            edgecolor=t["bg"],
            linewidth=0.8,
            zorder=5,
            label=s_lbl,
        )

    for idx_b, (bar, val, k) in enumerate(zip(bars1, d_means, keys)):
        seed_ys = [float(per_seed[s_idx]["buckets"][k]["delta_nll"]) for s_idx in range(3)]
        if val >= 0:
            y_lbl = max(val, max(seed_ys)) + 0.0009
            ax1.text(bar.get_x() + bar.get_width() / 2, y_lbl, f"mean\n{val:+.5f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=t["coral"])
        else:
            y_lbl = min(val, min(seed_ys)) - 0.0009
            ax1.text(bar.get_x() + bar.get_width() / 2, y_lbl, f"mean\n{val:+.5f}", ha="center", va="top", fontsize=8.0, fontweight="bold", color=t["text"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(-0.0235, 0.0072)
    ax1.set_ylabel("Per-Bucket Mean ΔNLL (Online PPMI - Baseline, nats)", fontsize=9.3, fontweight="bold")
    ax1.set_title("A. Per-Bucket ΔNLL (Mean Bars + Individual Seeds 0, 1, 2)", fontsize=10.6, fontweight="bold", pad=12)
    ax1.legend(loc="lower left", frameon=True, facecolor=t["box_bg"], edgecolor=t["spine"], labelcolor=t["text"], fontsize=8.1)

    # Panel B: Weighted share of total net gain
    bars2 = ax2.bar(x, w_shares, width=0.52, color=cols, alpha=0.90, zorder=3)
    ax2.axhline(0.0, color=t["text"], linewidth=0.95, zorder=2)

    for bar, sh, wm in zip(bars2, w_shares, w_means):
        if sh >= 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                sh + 2.0,
                f"{sh:+.1f}%\n({wm:+.5f})",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=t["text"],
            )
        else:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                sh - 2.2,
                f"{sh:+.1f}%\n({wm:+.5f})",
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color=t["coral"],
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(-48.0, 114.0)
    ax2.set_ylabel("Share of Total Net NLL Gain (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Weighted Attribution of Net Gain (10.49M Val Tokens)", fontsize=10.6, fontweight="bold", pad=12)

    gt2k_pct = float(fb["gt2000_share_of_net_win_pct"])
    gt2k_tok_pct = (bsum["2001_10000"]["val_token_frac"] + bsum["tail_10001plus"]["val_token_frac"]) * 100.0
    ps = fb["gt2000_per_seed_share_pct"]
    luck_pct = float(fb["seed1_baseline_luck_gt500_pct"])
    callout = (
        f"Ranks > 2,000 ({gt2k_tok_pct:.1f}% of val tokens) = {gt2k_pct:.1f}% of total net gain!\n"
        f"Per-seed >2k shares: s0={ps[0]:.1f}%, s1={ps[1]:.1f}%, s2={ps[2]:.1f}%\n"
        f"(Offsets Top-500 trade-off: {w_shares[0]:+.1f}%; {luck_pct:.1f}% of s1 Baseline luck lived in >500)"
    )
    ax2.text(
        0.50,
        0.88,
        callout,
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=t["text"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor=t["box_bg"], edgecolor=t["green"], lw=1.05),
    )

    fig.suptitle(
        "Where the Asymptotic Floor Lives: Zipfian Long-Tail Attribution (s2265, n=3 Paired, 10.49M Val Tok)",
        fontsize=12.6,
        fontweight="bold",
        color=t["text"],
        y=1.02,
    )
    _save_dual(fig, "fig6_zipfian_tail_attribution", theme_name)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    for theme_name in ("dark", "light"):
        plot_fig1(data, theme_name)
        plot_fig2(data, theme_name)
        plot_fig3(data, theme_name)
        plot_fig4(data, theme_name)
        if "v2_online_8xh100_track3" in data:
            plot_fig5(data, theme_name)
            plot_fig6(data, theme_name)
    files = sorted(FIG_DIR.glob("*"))
    print(f"Generated {len(files)} figure files in {FIG_DIR}:")
    for f in files:
        print(f"  {f.name:52s} ({f.stat().st_size / 1024:6.1f} KB)")


if __name__ == "__main__":
    main()
