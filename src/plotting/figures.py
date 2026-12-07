"""Publication-grade Matplotlib diagnostic figures with neutral scientific labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe Okabe-Ito + distinguishable cascade / ablation styles
METHOD_STYLES: Dict[str, Dict[str, Any]] = {
    "msp": {"label": "MSP (Naive)", "color": "#0072B2", "ls": "-"},
    "entropy": {"label": "Entropy", "color": "#56B4E9", "ls": "--"},
    "temp_msp": {"label": "Temp-Scaled MSP", "color": "#E69F00", "ls": "-."},
    "voc_prob_only": {"label": "VoC Disagr. (Prob-Only)", "color": "#8C564B", "ls": ":"},
    "voc_disagreement": {"label": "VoC Disagr. (Self-Sup)", "color": "#CC79A7", "ls": ":"},
    "voc_disagreement_tailw": {"label": "VoC Disagr. (Tail-W, Self-Sup)", "color": "#009E73", "ls": "-"},
    "voc_rescue_tailw": {"label": "VoC Rescue (Sup., Clean Cal)", "color": "#117733", "ls": "--"},
    "cascade_temp_msp": {"label": "2-Stage Cascade (Temp-MSP)", "color": "#882255", "ls": "-."},
    "cascade_voc": {"label": "2-Stage Cascade (VoC)", "color": "#AA4499", "ls": "-"},
    "oracle": {"label": "Oracle Counterfactual", "color": "#333333", "ls": "--"},
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "savefig.bbox": "tight",
        }
    )


def _save_both(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"))
    fig.savefig(out_stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def plot_fig1_hidden_collapse_frontier(
    curves: Dict[str, List[Dict[str, float]]],
    crc_points: Dict[str, Dict[str, float]],
    out_stem: Path,
    dataset_title: str = "CIFAR-100-LT (rho=100)",
    static_tiny_point: Optional[Dict[str, float]] = None,
) -> None:
    """Figure 1: Neutral 3-panel Compute Frontier — Overall Acc, Tail Recall, and PTKR."""
    _apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1))

    panels = [
        ("overall_acc", "Overall Accuracy (%)", "(a) Overall Accuracy vs. Compute", 100.0),
        ("tail_recall", "Tail / Rare Recall (%)", "(b) Tail Recall vs. Compute", 100.0),
        ("ptkr", "Premature Tail-Kill Rate (%)", "(c) PTKR vs. Compute (Lower Is Safer)", 100.0),
    ]

    max_x = 1.03
    if any(k.startswith("cascade_") for k in curves):
        max_x = 1.30

    for ax, (key, ylabel, title, scale) in zip(axes, panels):
        for name, rows in curves.items():
            style = METHOD_STYLES.get(name, {"label": name, "color": "gray", "ls": "-"})
            xs = np.array([r["avg_compute"] for r in rows])
            ys = np.array([r[key] * scale for r in rows])
            order = np.argsort(xs)
            ax.plot(
                xs[order],
                ys[order],
                label=style["label"],
                color=style["color"],
                linestyle=style["ls"],
                linewidth=1.9,
                alpha=0.92,
            )

        crc_focus = (
            "temp_msp_a0.02"
            if "temp_msp_a0.02" in crc_points
            else ("msp_a0.02" if "msp_a0.02" in crc_points else None)
        )
        if crc_focus is not None:
            pt = crc_points[crc_focus]
            if not np.isnan(pt.get(key, float("nan"))):
                ax.scatter(
                    [pt["avg_compute"]],
                    [pt[key] * scale],
                    color="#D55E00",
                    marker="D",
                    s=85,
                    zorder=6,
                    edgecolors="black",
                    linewidths=0.8,
                    label="Marginal CRC (Temp-MSP, alpha=0.02)" if ax is axes[0] else None,
                )
                ax.axvline(pt["avg_compute"], color="#D55E00", linestyle=":", alpha=0.50, linewidth=1.3)

        # Static ViT-Tiny compute floor baseline (undefined for intra-model PTKR)
        if static_tiny_point is not None and key != "ptkr":
            static_val = static_tiny_point.get(key)
            if static_val is not None and not np.isnan(static_val):
                ax.scatter(
                    [static_tiny_point["avg_compute"]],
                    [static_val * scale],
                    marker="*",
                    s=160,
                    color="#000000",
                    zorder=7,
                    label="Static ViT-Tiny" if ax is axes[0] else None,
                )

        ax.set_xlabel("Mean Relative Compute (FLOP Fraction)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0.18, max_x)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=min(len(labels), 4),
        frameon=False,
    )
    fig.suptitle(f"Adaptive Compute vs. Tail Safety — {dataset_title}", y=1.20, fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save_both(fig, out_stem)


def plot_fig2_stratified_depth_and_confidence(
    shallow_msp: np.ndarray,
    chosen_depths: np.ndarray,
    subgroups: np.ndarray,
    exit_depths: Sequence[int],
    out_stem: Path,
    router_label: str = "Temp-Scaled MSP (CRC alpha=0.02)",
) -> None:
    """Figure 2: Shallow-exit confidence distribution & chosen exit depths by subpopulation."""
    _apply_pub_style()
    fig, (ax_conf, ax_depth) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    groups = [
        (0, "Head / Normal", "#0072B2"),
        (2, "Tail / Rare Class", "#D55E00"),
        (3, "Unseen Aleatoric Probe", "#009E73"),
    ]

    bins = np.linspace(0.0, 1.0, 21)
    for sg_id, label, color in groups:
        mask = subgroups == sg_id
        if np.any(mask):
            ax_conf.hist(
                shallow_msp[mask],
                bins=bins,
                density=True,
                alpha=0.45,
                color=color,
                edgecolor=color,
                linewidth=1.2,
                label=f"{label} (n={int(np.sum(mask))})",
            )
    ax_conf.set_xlabel(f"Shallow Exit (Depth {exit_depths[0]}) Calibrated Max Softmax Confidence")
    ax_conf.set_ylabel("Density")
    ax_conf.set_title("(a) Shallow Confidence by Subpopulation")
    ax_conf.legend(frameon=False)

    depths_arr = np.array(exit_depths)
    x_pos = np.arange(len(depths_arr))
    width = 0.25
    offset = -width
    for sg_id, label, color in groups:
        mask = subgroups == sg_id
        if not np.any(mask):
            continue
        fracs = [float(np.mean(chosen_depths[mask] == d)) * 100.0 for d in depths_arr]
        ax_depth.bar(x_pos + offset, fracs, width=width, color=color, alpha=0.85, label=label)
        offset += width

    ax_depth.set_xticks(x_pos)
    ax_depth.set_xticklabels([f"Exit {d}" for d in depths_arr])
    ax_depth.set_ylabel("Samples Exiting at Depth (%)")
    ax_depth.set_title(f"(b) Exit Distribution — {router_label}")
    ax_depth.legend(frameon=False)

    fig.tight_layout()
    _save_both(fig, out_stem)


def plot_fig3_four_outcome_audit(
    audits_by_method: Dict[str, Dict[str, float]],
    out_stem: Path,
    target_compute: float = 0.50,
) -> None:
    """Figure 3: Stacked 4-outcome breakdown of escalated compute at matched compute budget."""
    _apply_pub_style()
    methods = list(audits_by_method.keys())
    labels = [METHOD_STYLES.get(m, {"label": m})["label"] for m in methods]

    buckets = [
        ("tail_recovered", "Tail Error Recovered", "#009E73"),
        ("head_med_recovered", "Head/Med Error Recovered", "#56B4E9"),
        ("aleatoric_both_wrong", "Unrecoverable / Aleatoric Waste", "#D55E00"),
        ("redundant_or_overthink", "Redundant / Overthinking", "#BBBBBB"),
    ]

    fig, ax = plt.subplots(figsize=(9.5, max(3.4, 0.68 * len(methods) + 1.5)))
    y_pos = np.arange(len(methods))
    left = np.zeros(len(methods))

    for key, b_label, color in buckets:
        vals = np.array([audits_by_method[m][key] * 100.0 for m in methods])
        ax.barh(y_pos, vals, left=left, color=color, edgecolor="white", height=0.58, label=b_label)
        for i, v in enumerate(vals):
            if v >= 7.0:
                ax.text(
                    left[i] + v / 2.0,
                    y_pos[i],
                    f"{v:.0f}%",
                    va="center",
                    ha="center",
                    color="white" if color != "#BBBBBB" else "black",
                    fontsize=8.5,
                    fontweight="bold",
                )
        left += vals

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Escalated Deep Compute (%)")
    ax.set_title(f"Allocation of Escalated Compute (Matched Budget ~ {target_compute:.2f} FLOPs)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    fig.tight_layout()
    _save_both(fig, out_stem)
