"""Generate 4 publication-grade 300 DPI showcase figures from results/*.json/.csv.

All plotted values are read strictly from the sanitized summary files under
`results/`. No raw EEG files, checkpoints, or private paths are required.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "assets"

# Clean IEEE/Nature-inspired typography & colorblind-safe Okabe-Ito palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "amber": "#E69F00",
    "vermilion": "#D55E00",
    "crimson": "#B22222",
    "purple": "#7A5195",
    "slate": "#5C6B73",
    "light_gray": "#D9E1E8",
    "bg_tint": "#F4F7FA",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#44515A",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#DCE3E8",
            "grid.linewidth": 0.65,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD4DB",
            "legend.fontsize": 8.0,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def plot_fig1_path1() -> None:
    data = json.loads((RESULTS_DIR / "path1_acc_calibration.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.15, 1.05]}
    )
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Session 2 3-baseline LOSO (n=27 confirm)
    ax = axes[0]
    s2 = data["session2_phase1_loso"]
    ks = np.arange(len(s2["k_grid"]))
    ax.plot(
        ks,
        s2["ba_confirm27_pct"]["full_ft"],
        "-o",
        color=PALETTE["blue"],
        lw=2.3,
        ms=6,
        label="Pretrain + Full FT",
    )
    ax.plot(
        ks,
        s2["ba_confirm27_pct"]["source_only"],
        "--s",
        color=PALETTE["slate"],
        lw=1.8,
        ms=5,
        label="Source-only (0-shot)",
    )
    ax.plot(
        ks,
        s2["ba_confirm27_pct"]["target_only"],
        ":^",
        color=PALETTE["amber"],
        lw=1.9,
        ms=5.5,
        label="Target-only",
    )
    ax.annotate(
        "+7.99 pp\n(full-28: +8.17 pp)",
        xy=(3, s2["ba_confirm27_pct"]["full_ft"][3]),
        xytext=(1.75, 58.6),
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["navy"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 1.0},
    )
    ax.set_xticks(ks, [f"K={k}" for k in s2["k_grid"]])
    ax.set_ylim(34, 62)
    ax.set_ylabel("Balanced Accuracy (%)")
    ax.set_title("A. Session 2 MI (n=27 Confirm, 3-Class)")
    ax.legend(loc="lower right")

    # Panel B: BNCI2014001 Accuracy vs Calibration CE (bubble size = Brier)
    ax = axes[1]
    bnci = data["bnci2014001_pooled8_dbconformer_moe_audit"]
    methods = [
        ("pooled8_source", "Pooled8 Source", PALETTE["slate"], (1.66, 41.35)),
        ("pooled8_head_ft", "Head-only FT\n(Best Calib.)", PALETTE["teal"], (1.22, 45.10)),
        ("pooled8_full_ft", "Full FT\n(Best BA, Overconf.)", PALETTE["vermilion"], (1.58, 45.75)),
        ("pooled8_mixed_replay", "Mixed Replay", PALETTE["blue"], (1.21, 41.05)),
        ("pooled8_ren_head", "Ren Reweight", PALETTE["sky"], (1.55, 43.95)),
        ("uniform", "MoE Uniform", PALETTE["navy"], (1.21, 42.35)),
        ("mlp", "MoE MLP Gate", PALETTE["purple"], (1.46, 40.35)),
    ]
    for key, label, color, (tx, ty) in methods:
        ba_mean = float(np.mean(bnci["ba_by_k_pct"][key]))
        ce = bnci["probability_scores_cross_k"][key]["ce"]
        brier = bnci["probability_scores_cross_k"][key]["brier"]
        ax.scatter(
            ce, ba_mean, s=brier * 240, color=color, edgecolor="white", linewidth=1.2, zorder=4
        )
        ax.annotate(
            f"{label}\nBA {ba_mean:.2f}%, CE {ce:.3f}\nBrier {brier:.3f}",
            xy=(ce, ba_mean),
            xytext=(tx, ty),
            fontsize=6.5,
            color="#222C33",
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": color,
                "alpha": 0.96,
                "lw": 0.78,
            },
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.85},
            zorder=5,
        )
    # Show overconfidence arrow from Source -> Full FT
    s_ce = bnci["probability_scores_cross_k"]["pooled8_source"]["ce"]
    s_ba = float(np.mean(bnci["ba_by_k_pct"]["pooled8_source"]))
    f_ce = bnci["probability_scores_cross_k"]["pooled8_full_ft"]["ce"]
    f_ba = float(np.mean(bnci["ba_by_k_pct"]["pooled8_full_ft"]))
    ax.annotate(
        "",
        xy=(f_ce - 0.014, f_ba - 0.10),
        xytext=(s_ce + 0.014, s_ba + 0.15),
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.3, "ls": "--"},
    )
    ax.set_xlim(1.18, 2.02)
    ax.set_ylim(40.0, 47.45)
    ax.set_xlabel("Cross-K Test Cross-Entropy (↓ better calibration)")
    ax.set_ylabel("Cross-K Mean Balanced Accuracy (%)")
    ax.set_title("B. BNCI2014001 Accuracy vs Calibration Trade-off")
    ax.text(
        0.03,
        0.96,
        "Bubble area ∝ Brier score (↓ better)\n9 subj × 3 seeds (81/81 early-stopped)",
        transform=ax.transAxes,
        va="top",
        fontsize=7.0,
        color=PALETTE["slate"],
    )

    # Panel C: CHSZ & NICU K=1 Source Budget Trajectory -> FT20
    ax = axes[2]
    traj = data["epilepsy_dbconformer_sz_budget_trajectory_ft20"]["data"]
    budgets = ["fixed600", "epoch1", "epoch3", "epoch10"]
    b_labels = ["fixed600\n(~0.41 ep\nNICU)", "ep 1", "ep 3", "ep 10"]
    bx = np.arange(len(budgets))
    for ds, color, mk in [("CHSZ", PALETTE["blue"], "o"), ("NICU", PALETTE["teal"], "s")]:
        src_vals = [traj[ds]["1"][b]["source_query"] for b in budgets]
        ft_vals = [traj[ds]["1"][b]["target_ft20"] for b in budgets]
        ax.plot(bx, ft_vals, f"-{mk}", color=color, lw=2.2, ms=6, label=f"{ds} FT20 (K=1)")
        ax.plot(
            bx, src_vals, f"--{mk}", color=color, lw=1.4, ms=4.5, alpha=0.72, label=f"{ds} 0-shot"
        )
        for i in range(len(bx)):
            ax.annotate(
                "",
                xy=(bx[i], ft_vals[i] - 0.5),
                xytext=(bx[i], src_vals[i] + 0.5),
                arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9, "alpha": 0.45},
            )
    ax.annotate(
        "87.75%",
        (3, traj["CHSZ"]["1"]["epoch10"]["target_ft20"]),
        xytext=(2.55, 89.2),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["blue"],
    )
    ax.annotate(
        "66.54%",
        (3, traj["NICU"]["1"]["epoch10"]["target_ft20"]),
        xytext=(2.55, 68.1),
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["teal"],
    )
    ax.set_xticks(bx, b_labels)
    ax.set_ylim(54, 92)
    ax.set_ylabel("Balanced Accuracy / BCA (%)")
    ax.set_title("C. Clinical Epilepsy K=1 Budget → FT20")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.43), fontsize=7.2)

    fig.suptitle(
        "Path 1: Source Pretraining + Controlled-Step Fine-Tuning & Accuracy–Calibration Trade-off",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(ASSETS_DIR / "fig1_path1_acc_vs_calibration.png")
    plt.close(fig)


def plot_fig2_path2() -> None:
    data = json.loads((RESULTS_DIR / "path2_moe_oof_ce_and_prior.json").read_text(encoding="utf-8"))
    with (RESULTS_DIR / "path2_prior_per_patient.csv").open(encoding="utf-8") as f:
        pp_rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(
        1, 3, figsize=(16.0, 4.7), gridspec_kw={"width_ratios": [1.05, 1.05, 1.18]}
    )
    fig.subplots_adjust(wspace=0.28)

    # Panel A: DBConformer_SZ K=1 OOF-CE & Top-1/4 Pruning vs Random & Prior
    ax = axes[0]
    p_round = data["physiology_prior_round1_k1_seeds01"]
    keys = [
        ("random_top_quarter_mean", "Random\n1/4 (×32)"),
        ("uniform", "Uniform\nAll"),
        ("ce_weighted", "OOF-CE\nWeighted"),
        ("ce_top_quarter", "OOF-CE\nTop-1/4"),
        ("physiology_only", "Physio.\nOnly"),
        ("physiology_ce", "Physio.+CE\n(1:1)"),
    ]
    x = np.arange(len(keys))
    w = 0.36
    chsz_vals = [p_round["CHSZ"]["means"][k]["BCA"] for k, _ in keys]
    nicu_vals = [p_round["NICU"]["means"][k]["BCA"] for k, _ in keys]
    b1 = ax.bar(x - w / 2, chsz_vals, w, color=PALETTE["blue"], label="CHSZ (27 pts)")
    b2 = ax.bar(x + w / 2, nicu_vals, w, color=PALETTE["teal"], label="NICU (39 pts)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.35,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                rotation=90,
            )
    ax.annotate(
        "+4.21 pp\nvs rand 1/4",
        xy=(3 - w / 2, chsz_vals[3] + 3.2),
        xytext=(1.7, 94.3),
        fontsize=6.8,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.9},
    )
    ax.annotate(
        "+2.02 pp",
        xy=(3 + w / 2, nicu_vals[3] + 3.0),
        xytext=(3.28, 78.8),
        fontsize=6.8,
        fontweight="bold",
        color=PALETTE["teal"],
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": PALETTE["teal"],
            "lw": 0.65,
            "alpha": 0.95,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
    )
    ax.set_xticks(x, [lbl for _, lbl in keys], fontsize=7.6)
    ax.set_ylim(63, 98.5)
    ax.set_ylabel("Balanced Accuracy / BCA (%)")
    ax.set_title("A. K=1 Expert Aggregation (DBConformer_SZ)")
    ax.legend(loc="upper right", fontsize=7.4)

    # Panel B: 4-Backbone K=1 Replication
    ax = axes[1]
    rows4 = data["stage1_4backbone_k1_seeds01"]
    backbones = ["EEGNet", "DBConformer", "EEGWaveNet", "SlimSeiz"]
    bx = np.arange(len(backbones))
    w4 = 0.19
    for ds, sub_x_off, c_single, c_exp in [
        ("CHSZ", -0.20, "#99C2DC", PALETTE["blue"]),
        ("NICU", +0.20, "#8ED1BC", PALETTE["teal"]),
    ]:
        lookup = {r["backbone"]: r for r in rows4 if r["dataset"] == ds}
        s_vals = [lookup[b]["best_single_bac"] for b in backbones]
        e_vals = [lookup[b]["best_expert_bac"] for b in backbones]
        ax.bar(bx + sub_x_off - w4 / 2, s_vals, w4, color=c_single, label=f"{ds} Best Single")
        ax.bar(bx + sub_x_off + w4 / 2, e_vals, w4, color=c_exp, label=f"{ds} Best OOF-Exp")
    ax.set_xticks(bx, backbones, fontsize=8.0)
    ax.set_ylim(55, 93)
    ax.set_ylabel("Balanced Accuracy / BAC (%)")
    ax.set_title("B. 4-Backbone K=1 Expert vs Best Single")
    ax.legend(loc="upper right", ncol=2, fontsize=6.6)

    # Panel C: Per-patient paired deltas (Physiology+CE - OOF-CE)
    ax = axes[2]
    chsz_d = sorted(
        [(r["patient_id"], float(r["delta_bca_pp"])) for r in pp_rows if r["dataset"] == "CHSZ"],
        key=lambda t: t[1],
    )
    nicu_d = sorted(
        [(r["patient_id"], float(r["delta_bca_pp"])) for r in pp_rows if r["dataset"] == "NICU"],
        key=lambda t: t[1],
    )
    all_pts = chsz_d + nicu_d
    sep = len(chsz_d)
    px = np.concatenate([np.arange(len(chsz_d)), np.arange(len(nicu_d)) + sep + 2.5])
    py = np.array([v for _, v in all_pts])
    colors = [
        PALETTE["crimson"] if v <= -3.0 else (PALETTE["teal"] if v >= 3.0 else PALETTE["slate"])
        for v in py
    ]
    ax.axhline(0, color="#222C33", lw=1.0)
    ax.bar(px, py, width=0.82, color=colors, edgecolor="none", alpha=0.92)
    ax.axvline(sep + 0.75, color="#8D99A6", ls=":", lw=1.1)
    # Annotations for CHSZ worst-3 & NICU top-3
    ax.annotate(
        "C17: −8.14\nC24: −5.13\nC19: −4.72 pp",
        xy=(0.5, -8.14),
        xytext=(3.0, -9.8),
        fontsize=6.9,
        color=PALETTE["crimson"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["crimson"], "lw": 0.9},
    )
    ax.annotate(
        "N40: +18.43\nN73: +11.91\nN62: +6.42 pp",
        xy=(px[-1], 18.43),
        xytext=(px[-26], 14.5),
        fontsize=6.9,
        color=PALETTE["teal"],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": PALETTE["teal"], "lw": 0.9},
    )
    ax.text(
        sep * 0.45,
        18.0,
        "CHSZ (n=27)\nMean −0.75 pp\nCI [−1.70, +0.10]",
        ha="center",
        va="top",
        fontsize=6.8,
        color=PALETTE["navy"],
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": PALETTE["bg_tint"],
            "edgecolor": "#CBD4DB",
        },
    )
    ax.text(
        sep + 2.5 + len(nicu_d) * 0.40,
        -6.5,
        "NICU (n=39)\nMean +0.56 pp, Med 0.00\nCI [−0.54, +1.91]\nExcl. top-3 (n=36): −0.41 pp",
        ha="center",
        va="top",
        fontsize=6.5,
        color=PALETTE["navy"],
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": PALETTE["bg_tint"],
            "edgecolor": "#CBD4DB",
        },
    )
    ax.set_xticks([])
    ax.set_ylim(-11.2, 21.0)
    ax.set_xlabel("Patients Sorted by ΔBCA within Each Cohort")
    ax.set_ylabel("ΔBCA: Physio.+CE − OOF-CE (pp)")
    ax.set_title("C. Unconditional 1:1 Prior Tail Heterogeneity")

    fig.suptitle(
        "Path 2: Multi-Source OOF-CE Expert Pruning & Unsupervised Physiology Prior Boundary (K=1)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(ASSETS_DIR / "fig2_path2_oof_ce_pruning_and_prior.png")
    plt.close(fig)


def plot_fig3_path3() -> None:
    data = json.loads((RESULTS_DIR / "path3_kgrid_bnci2014001.json").read_text(encoding="utf-8"))
    ts6 = data["table_s6_bnci2014001_kgrid"]["metrics"]["DBConformer_S6"]
    ks = [0, 1, 2, 5, 10, 20]
    xk = np.arange(len(ks))
    k_labels = [f"K={k}" for k in ks]

    fig, axes = plt.subplots(
        1, 3, figsize=(16.0, 4.7), gridspec_kw={"width_ratios": [1.15, 1.05, 0.98]}
    )
    fig.subplots_adjust(wspace=0.27)

    series = [
        ("moe_linear_probe_oof_ce", "MoE Linear Probe (OOF-CE)", PALETTE["navy"], "-o", 2.3),
        ("moe_shrink_proto_oof_ce", "MoE Shrink Proto (OOF-CE)", PALETTE["teal"], "-s", 2.3),
        ("moe_target_proto_uniform", "MoE Target Proto (Uni)", PALETTE["sky"], "--^", 1.7),
        ("pooled_shrink_proto", "Pooled Shrink Proto", PALETTE["blue"], "-D", 1.9),
        ("pooled_target_proto", "Pooled Target Proto", "#7EA8C9", ":v", 1.6),
        ("pooled_linear_probe", "Pooled Linear Probe", PALETTE["amber"], "--P", 1.6),
        ("pooled_full_ft", "Pooled Full FT (100 steps)", PALETTE["vermilion"], "-.", 1.6),
        ("moe_native_uniform", "MoE Native Head (0-shot)", PALETTE["slate"], ":", 1.5),
    ]

    # Panel A: BA vs K
    ax = axes[0]
    ax.axvspan(0.7, 2.35, color="#009E73", alpha=0.07, label="_nolegend_")
    ax.axvspan(3.65, 5.25, color="#1B365D", alpha=0.07, label="_nolegend_")
    ax.text(
        1.52,
        57.0,
        "Regime I\nShrinkage Proto",
        ha="center",
        va="top",
        fontsize=6.9,
        color=PALETTE["teal"],
        fontweight="bold",
    )
    ax.text(
        4.45,
        57.0,
        "Regime II\nCalibrated MoE Probe",
        ha="center",
        va="top",
        fontsize=6.9,
        color=PALETTE["navy"],
        fontweight="bold",
    )
    for key, label, color, fmt, lw in series:
        xs_i, ys_i = [], []
        for i, k in enumerate(ks):
            if key in ts6[str(k)]:
                xs_i.append(i)
                ys_i.append(ts6[str(k)][key]["ba"])
        ax.plot(xs_i, ys_i, fmt, color=color, lw=lw, ms=5.0, label=label)
    # K=0 pooled_native star
    ax.scatter(
        [0],
        [ts6["0"]["pooled_native"]["ba"]],
        marker="*",
        s=110,
        color=PALETTE["vermilion"],
        zorder=6,
        label="Pooled Native (K=0)",
    )
    ax.annotate(
        "53.90%\n(9/9 vs nat)",
        xy=(5, ts6["20"]["moe_linear_probe_oof_ce"]["ba"]),
        xytext=(2.55, 50.8),
        fontsize=6.6,
        fontweight="bold",
        color=PALETTE["navy"],
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": PALETTE["navy"],
            "lw": 0.6,
            "alpha": 0.92,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 0.9},
    )
    ax.annotate(
        "K=1: 40.62%\n(+6.04 vs tgt)",
        xy=(1, ts6["1"]["pooled_shrink_proto"]["ba"]),
        xytext=(0.05, 46.8),
        fontsize=6.6,
        fontweight="bold",
        color=PALETTE["blue"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.9},
    )
    ax.set_xticks(xk, k_labels)
    ax.set_ylim(31, 58.2)
    ax.set_ylabel("Balanced Accuracy (%)")
    ax.set_title("A. Table-S6 DBConformer_S6 Continuum (BA %)")
    ax.legend(loc="lower right", fontsize=6.2, ncol=1)

    # Panel B: Test Cross-Entropy (↓) vs K
    ax = axes[1]
    ce_keys = [
        ("pooled_linear_probe", "Pooled Linear Probe", PALETTE["amber"], "--P", 1.9),
        ("pooled_shrink_proto", "Pooled Shrink Proto", PALETTE["blue"], "-D", 1.9),
        ("pooled_target_proto", "Pooled Target Proto", "#7EA8C9", ":v", 1.5),
        ("moe_shrink_proto_oof_ce", "MoE Shrink Proto (OOF-CE)", PALETTE["teal"], "-s", 2.2),
        ("moe_linear_probe_oof_ce", "MoE Linear Probe (OOF-CE)", PALETTE["navy"], "-o", 2.3),
        ("pooled_full_ft", "Pooled Full FT", PALETTE["vermilion"], "-.", 1.6),
    ]
    for key, label, color, fmt, lw in ce_keys:
        xs_i, ys_i = [], []
        for i, k in enumerate(ks):
            if key in ts6[str(k)]:
                xs_i.append(i)
                ys_i.append(ts6[str(k)][key]["ce"])
        ax.plot(xs_i, ys_i, fmt, color=color, lw=lw, ms=5.0, label=label)
    ax.annotate(
        "K=1 LP: CE=3.514\n(shrink cuts −1.990)",
        xy=(1, ts6["1"]["pooled_linear_probe"]["ce"]),
        xytext=(1.85, 2.38),
        fontsize=6.9,
        fontweight="bold",
        color=PALETTE["vermilion"],
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "white",
            "edgecolor": PALETTE["vermilion"],
            "lw": 0.65,
            "alpha": 0.94,
        },
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.0},
    )
    ax.annotate(
        "K=20: CE=1.097",
        xy=(5, ts6["20"]["moe_linear_probe_oof_ce"]["ce"]),
        xytext=(3.55, 0.92),
        fontsize=6.9,
        fontweight="bold",
        color=PALETTE["navy"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 0.9},
    )
    ax.set_xticks(xk, k_labels)
    ax.set_ylim(0.84, 3.80)
    ax.set_ylabel("Test Cross-Entropy (↓ better)")
    ax.set_title("B. Calibration Trajectory Across K=0..20")
    ax.legend(loc="upper right", fontsize=6.5)

    # Panel C: 5-seed BNCI E-group K=10 per-subject waterfall
    ax = axes[2]
    e_sub = data["bnci2014001_dbconformer_5seed_af_summary"][
        "k10_e_target_fixed_vs_scratch_uniform_by_subject"
    ]
    items = sorted(e_sub.items(), key=lambda kv: kv[1]["delta_pp"])
    sids = [k for k, _ in items]
    deltas = [v["delta_pp"] for _, v in items]
    y_pos = np.arange(len(sids))
    bar_colors = [PALETTE["crimson"] if d < 0 else PALETTE["teal"] for d in deltas]
    ax.axvline(0, color="#222C33", lw=1.0)
    ax.barh(y_pos, deltas, color=bar_colors, height=0.68)
    for i, d in enumerate(deltas):
        ha = "left" if d >= 0 else "right"
        off = 0.35 if d >= 0 else -0.35
        ax.text(d + off, i, f"{d:+.2f}", va="center", ha=ha, fontsize=7.3, fontweight="bold")
    ax.set_yticks(y_pos, sids, fontsize=8.0)
    ax.set_xlim(-3.2, 22.8)
    ax.set_xlabel("ΔBA: Target Proto + Fixed − Native Uni (pp)")
    ax.set_title("C. E-Group K=10 (5 Seeds, 8/9 Improved)")
    ax.text(
        0.97,
        0.14,
        "Mean: +6.49 pp\n59.56% vs 53.07%\nWorst tail: −0.31 pp",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": PALETTE["bg_tint"],
            "edgecolor": "#CBD4DB",
        },
    )

    fig.suptitle(
        "Path 3: Frozen Multi-Source Prototype & Empirical-Bayes Shrinkage Continuum (BNCI2014001)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(ASSETS_DIR / "fig3_path3_kgrid_shrinkage_continuum.png")
    plt.close(fig)


def plot_fig4_falsified() -> None:
    items = json.loads((RESULTS_DIR / "falsified_hypotheses.json").read_text(encoding="utf-8"))
    # Sort ascending so positive anchors sit at top, largest drops at bottom
    items = sorted(items, key=lambda d: d["delta_pp"])

    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    y = np.arange(len(items))
    vals = [d["delta_pp"] for d in items]
    labels = [f"{d['id']}  {d['name_en']}" for d in items]
    color_map = {
        "falsified": PALETTE["crimson"],
        "boundary": PALETTE["amber"],
        "verified_positive": PALETTE["teal"],
    }
    colors = [color_map[d["status"]] for d in items]

    ax.axvline(0.0, color="#1F2933", lw=1.2, zorder=3)
    ax.barh(
        y, vals, color=colors, height=0.66, alpha=0.92, edgecolor="white", linewidth=0.6, zorder=4
    )

    for i, d in enumerate(items):
        v = d["delta_pp"]
        short_ctrl = {
            "F10": "vs native-head uniform (53.07%)",
            "F11": "vs pure target proto (34.59%)",
        }.get(d["id"], d["control"])
        if v >= 0:
            ax.text(
                v + 0.28,
                i,
                f"{v:+.2f} pp  ({short_ctrl})",
                va="center",
                ha="left",
                fontsize=7.4,
                color="#1F2933",
                fontweight="bold",
            )
        else:
            ax.text(
                v - 0.28,
                i,
                f"{v:+.2f} pp",
                va="center",
                ha="right",
                fontsize=7.4,
                color="#1F2933",
                fontweight="bold",
            )
            # Put short control description on the positive side so labels never clip!
            ax.text(
                0.28,
                i,
                f"vs {short_ctrl}",
                va="center",
                ha="left",
                fontsize=6.9,
                color=PALETTE["slate"],
            )

    ax.set_yticks(y, labels, fontsize=8.3)
    ax.set_xlim(-16.8, 17.8)
    ax.set_xlabel("Paired Δ Balanced Accuracy vs Matched-Budget Baseline (pp)")
    ax.set_title(
        "Matched-Budget Falsification Landscape vs Verified Positive Anchors",
        fontsize=12.2,
        fontweight="bold",
        pad=12,
    )

    handles = [
        mpl.patches.Patch(color=PALETTE["teal"], label="Verified Positive Anchor"),
        mpl.patches.Patch(color=PALETTE["amber"], label="Null / Tail-Negative Boundary"),
        mpl.patches.Patch(color=PALETTE["crimson"], label="Falsified Under Matched Budget"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.0)
    fig.savefig(ASSETS_DIR / "fig4_falsified_hypotheses_landscape.png")
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    plot_fig1_path1()
    plot_fig2_path2()
    plot_fig3_path3()
    plot_fig4_falsified()
    print(f"Generated 4 figures in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
