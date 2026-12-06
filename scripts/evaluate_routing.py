#!/usr/bin/env python3
"""Evaluate all routing baselines + Marginal CRC + VoC Gate and generate Figures 1–3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting.figures import (
    plot_fig1_hidden_collapse_frontier,
    plot_fig2_stratified_depth_and_confidence,
    plot_fig3_four_outcome_audit,
)
from src.routing import (
    bootstrap_metric_ci,
    calibrate_marginal_crc,
    compute_entropy_scores,
    compute_four_outcome_audit,
    compute_msp_scores,
    compute_oracle_scores,
    compute_temp_scaled_msp_scores,
    evaluate_routed_predictions,
    fit_exit_temperatures,
    route_samples,
    sweep_router_curve,
)
from src.utils import ensure_dir, load_config, save_json


def _to_numpy_dict(d: Dict[int, torch.Tensor]) -> Dict[int, np.ndarray]:
    return {int(k): v.float().numpy() for k, v in d.items()}


def _find_closest_compute_row(rows: List[Dict[str, float]], target_compute: float) -> Dict[str, float]:
    return min(rows, key=lambda r: abs(r["avg_compute"] - target_compute))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run diagnostic routing analysis & generate Figs 1–3.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run dir with cache_cal.pt & cache_test.pt.")
    parser.add_argument(
        "--static-baseline",
        type=str,
        default=None,
        help="Optional path to static_baseline.json (e.g. ViT-Tiny compute floor).",
    )
    parser.add_argument("--target-audit-compute", type=float, default=0.50, help="Compute budget for Fig 3.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = Path(args.run_dir)
    fig_dir = ensure_dir(run_dir / "figures")

    cal = torch.load(run_dir / "cache_cal.pt", map_location="cpu", weights_only=False)
    test = torch.load(run_dir / "cache_test.pt", map_location="cpu", weights_only=False)

    exit_depths = [int(d) for d in cal["exit_depths"]]
    rel_compute_map = {int(k): float(v) for k, v in cal["relative_compute"].items()}

    cal_logits = _to_numpy_dict(cal["logits"])
    test_logits = _to_numpy_dict(test["logits"])
    cal_labels = cal["labels"].numpy().astype(np.int64)
    test_labels = test["labels"].numpy().astype(np.int64)
    test_subgroups = test["subgroups"].numpy().astype(np.int64)
    test_groups = test["group_ids"].numpy().astype(np.int64)

    # 1. Fit per-exit temperature scaling strictly on Cal
    temps = fit_exit_temperatures(cal_logits, cal_labels, exit_depths)
    print(f"[Temp Scaling fitted on Cal] { {d: round(t, 3) for d, t in temps.items()} }")

    # 2. Build all router score dicts on Cal & Test
    cal_scores: Dict[str, Dict[int, np.ndarray]] = {
        "msp": compute_msp_scores(cal_logits, exit_depths),
        "entropy": compute_entropy_scores(cal_logits, exit_depths),
        "temp_msp": compute_temp_scaled_msp_scores(cal_logits, temps, exit_depths),
    }
    test_scores: Dict[str, Dict[int, np.ndarray]] = {
        "msp": compute_msp_scores(test_logits, exit_depths),
        "entropy": compute_entropy_scores(test_logits, exit_depths),
        "temp_msp": compute_temp_scaled_msp_scores(test_logits, temps, exit_depths),
        "oracle": compute_oracle_scores(test_logits, exit_depths),
    }

    voc_path = run_dir / "voc_scores.pt"
    if voc_path.exists():
        voc_blob = torch.load(voc_path, map_location="cpu", weights_only=False)
        for v_name in voc_blob["test_scores"]:
            cal_scores[v_name] = _to_numpy_dict(voc_blob["cal_scores"][v_name])
            test_scores[v_name] = _to_numpy_dict(voc_blob["test_scores"][v_name])
        print(f"[Loaded VoC scores] {list(voc_blob['test_scores'].keys())}")

    # 3. Sweep full threshold curves on Test
    r_cfg = cfg["routing"]
    thresholds = np.linspace(0.0, 1.0001, int(r_cfg.get("num_thresholds", 101)))
    curves: Dict[str, List[Dict[str, float]]] = {}
    for name, sc in test_scores.items():
        curves[name] = sweep_router_curve(
            sc, test_logits, test_labels, test_subgroups, exit_depths, rel_compute_map, thresholds
        )

    # 4. Calibrate Marginal Conformal Risk Control (Jazbec et al., NeurIPS 2024) on Cal -> Eval on Test
    alphas = [float(a) for a in r_cfg.get("conformal_alphas", [0.01, 0.02, 0.05])]
    n_boot = int(r_cfg.get("bootstrap_samples", 500))
    crc_summary: Dict[str, Dict[str, float]] = {}

    print("\n=== Marginal Conformal Risk Control (Calibrated on Cal -> Evaluated on Test) ===")
    print(
        f"{'Router @ alpha':<24} | {'tau':>5} | {'FLOPs':>5} | {'AccDrop':>7} | "
        f"{'TailRec':>7} | {'PTKR (95% CI)':>21} | {'AleatEsc':>8}"
    )
    print("-" * 96)

    fig2_depths_ref = None
    fig2_label_ref = "Temp-Scaled MSP (Marginal CRC alpha=0.02)"

    for base_router in ["msp", "temp_msp"]:
        for alpha in alphas:
            res = calibrate_marginal_crc(
                cal_scores[base_router],
                cal_logits,
                exit_depths,
                alpha=alpha,
                cal_labels=cal_labels,
                loss_mode="consistency",
            )
            depths, preds, probs = route_samples(
                test_scores[base_router], test_logits, exit_depths, res.tau
            )
            metrics = evaluate_routed_predictions(
                depths, preds, probs, test_logits, test_labels, test_subgroups, exit_depths, rel_compute_map
            )

            # Cluster/video-aware bootstrap 95% CI for PTKR
            def _ptkr_subset(idx: np.ndarray) -> float:
                m_sub = evaluate_routed_predictions(
                    depths[idx],
                    preds[idx],
                    probs[idx],
                    {d: arr[idx] for d, arr in test_logits.items()},
                    test_labels[idx],
                    test_subgroups[idx],
                    exit_depths,
                    rel_compute_map,
                )
                return m_sub["ptkr"]

            ptkr_pt, ptkr_lo, ptkr_hi = bootstrap_metric_ci(
                _ptkr_subset, test_groups, n_bootstrap=n_boot, seed=int(cfg["seed"])
            )
            metrics["tau"] = res.tau
            metrics["cal_crc_bound"] = res.cal_crc_upper_bound
            metrics["ptkr_ci_lo"] = ptkr_lo
            metrics["ptkr_ci_hi"] = ptkr_hi

            key = f"{base_router}_a{alpha:.2f}"
            crc_summary[key] = metrics

            if base_router == "temp_msp" and abs(alpha - 0.02) < 1e-6:
                fig2_depths_ref = depths
                fig2_label_ref = f"Temp-Scaled MSP (CRC a={alpha:.2f}, tau={res.tau:.2f})"

            print(
                f"{key:<24} | {res.tau:5.2f} | {metrics['avg_compute']:5.2f} | "
                f"{metrics['acc_drop']*100:+6.2f}% | {metrics['tail_recall']*100:6.2f}% | "
                f"{ptkr_pt*100:5.1f}% [{ptkr_lo*100:4.1f}, {ptkr_hi*100:4.1f}] | "
                f"{metrics['aleatoric_full_rate']*100:7.1f}%"
            )

    # 5. Matched-Compute 4-Outcome Audit (Figure 3)
    target_c = float(args.target_audit_compute)
    audits: Dict[str, Dict[str, float]] = {}
    matched_table: Dict[str, Dict[str, float]] = {}
    print(f"\n=== Matched-Compute Comparison (Target ~ {target_c:.2f} Relative FLOPs) ===")
    print(
        f"{'Router':<22} | {'FLOPs':>5} | {'Overall':>7} | {'TailRec':>7} | "
        f"{'PTKR':>6} | {'RTER':>6} | {'AleatWaste':>10}"
    )
    print("-" * 82)
    for name in [k for k in ["msp", "entropy", "temp_msp", "voc_unweighted", "voc_tail_weighted", "oracle"] if k in curves]:
        row = _find_closest_compute_row(curves[name], target_c)
        matched_table[name] = row
        depths, _, _ = route_samples(test_scores[name], test_logits, exit_depths, row["threshold"])
        if name != "oracle":
            audits[name] = compute_four_outcome_audit(
                depths, test_logits, test_labels, test_subgroups, exit_depths
            )
        print(
            f"{name:<22} | {row['avg_compute']:5.2f} | {row['overall_acc']*100:6.2f}% | "
            f"{row['tail_recall']*100:6.2f}% | {row['ptkr']*100:5.1f}% | "
            f"{row['rter']*100:5.1f}% | {row['aleatoric_full_rate']*100:9.1f}%"
        )

    # Load optional static compute-floor baseline (ViT-Tiny)
    static_pt: Optional[Dict[str, float]] = None
    if args.static_baseline and Path(args.static_baseline).exists():
        with open(args.static_baseline, "r", encoding="utf-8") as f:
            static_pt = json.load(f)

    # 6. Generate Figures 1–3
    ds_title = cfg["dataset"]["name"].upper().replace("_", "-")
    plot_fig1_hidden_collapse_frontier(
        curves=curves,
        crc_points=crc_summary,
        out_stem=fig_dir / "fig1_hidden_collapse_frontier",
        dataset_title=ds_title,
        static_tiny_point=static_pt,
    )

    if fig2_depths_ref is None:
        ref_row = _find_closest_compute_row(curves["temp_msp"], target_c)
        fig2_depths_ref, _, _ = route_samples(
            test_scores["temp_msp"], test_logits, exit_depths, ref_row["threshold"]
        )
        fig2_label_ref = f"Temp-Scaled MSP (Compute ~ {target_c:.2f})"

    plot_fig2_stratified_depth_and_confidence(
        shallow_msp=test_scores["temp_msp"][exit_depths[0]],
        chosen_depths=fig2_depths_ref,
        subgroups=test_subgroups,
        exit_depths=exit_depths,
        out_stem=fig_dir / "fig2_stratified_depth_and_confidence",
        router_label=fig2_label_ref,
    )

    plot_fig3_four_outcome_audit(
        audits_by_method=audits,
        out_stem=fig_dir / "fig3_four_outcome_audit",
        target_compute=target_c,
    )

    report = {
        "temperatures": {str(k): v for k, v in temps.items()},
        "crc_operating_points": crc_summary,
        "matched_compute_summary": matched_table,
        "four_outcome_audits": audits,
        "static_baseline": static_pt,
        "curves": curves,
    }
    save_json(report, run_dir / "routing_report.json")
    print(f"\nSaved routing_report.json and Figures 1–3 to: {fig_dir}")


if __name__ == "__main__":
    main()
