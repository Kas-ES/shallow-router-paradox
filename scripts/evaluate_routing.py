#!/usr/bin/env python3
"""Leak-free routing evaluation: clean T_l on Cal_Fit, exchangeable CRC on Cal_CRC,
Two-Stage Model Cascade (`ViT-Tiny -> ViT-Small`), & balanced + LT-prevalence Test eval.
"""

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

from src.models.voc_gate import build_voc_input_features, train_voc_gate_for_depth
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
    compute_lt_prevalence_weights,
    compute_msp_scores,
    compute_oracle_scores,
    compute_temp_scaled_msp_scores,
    evaluate_routed_predictions,
    fit_exit_temperatures,
    route_samples,
    sweep_router_curve,
)
from src.utils import ensure_dir, load_config, save_json, set_seed


def _to_numpy_dict(d: Dict[int, torch.Tensor]) -> Dict[int, np.ndarray]:
    return {int(k): v.float().numpy() for k, v in d.items()}


def _find_closest_compute_row(rows: List[Dict[str, float]], target_compute: float) -> Dict[str, float]:
    return min(rows, key=lambda r: abs(r["avg_compute"] - target_compute))


def _evaluate_two_stage_cascade(
    tiny_dir: Path,
    cal_fit_big: dict,
    cal_crc_big: dict,
    test_big: dict,
    cfg: dict,
    thresholds: np.ndarray,
    test_weights: Optional[np.ndarray],
    tiny_rel_flops: float = 0.27,
) -> Optional[Dict[str, List[Dict[str, float]]]]:
    """Evaluate a true 2-stage model cascade (`ViT-Tiny` -> `ViT-Small`) with non-shared compute:
      - Stage 0 (exit at Tiny):   compute = 0.27 FLOPs
      - Stage 1 (defer to Small): compute = 0.27 + 1.00 = 1.27 FLOPs
    Compares Cascade Temp-MSP vs. Cascade Self-Supervised VoC deferral.
    """
    needed = [tiny_dir / f"cache_{s}.pt" for s in ("cal_fit", "cal_crc", "test")]
    if not all(p.exists() for p in needed):
        print(f"[Cascade] Skipping 2-stage cascade: cache_cal_fit/cal_crc/test.pt not found in {tiny_dir}")
        return None

    t_fit = torch.load(needed[0], map_location="cpu", weights_only=False)
    t_crc = torch.load(needed[1], map_location="cpu", weights_only=False)
    t_test = torch.load(needed[2], map_location="cpu", weights_only=False)

    # Verify exact sample alignment between Tiny and Small caches
    assert torch.equal(t_test["labels"], test_big["labels"]), "Cascade alignment mismatch on Test!"
    assert torch.equal(t_fit["labels"], cal_fit_big["labels"]), "Cascade alignment mismatch on Cal_Fit!"

    tiny_d = int(t_fit["exit_depths"][-1])
    big_d = int(cal_fit_big["exit_depths"][-1])

    casc_depths = [0, 1]
    casc_compute = {0: float(tiny_rel_flops), 1: float(tiny_rel_flops + 1.0)}

    fit_logits = {0: t_fit["logits"][tiny_d].float().numpy(), 1: cal_fit_big["logits"][big_d].float().numpy()}
    test_logits = {0: t_test["logits"][tiny_d].float().numpy(), 1: test_big["logits"][big_d].float().numpy()}

    fit_labels = cal_fit_big["labels"].numpy().astype(np.int64)
    fit_sg = cal_fit_big["subgroups"].numpy().astype(np.int64)
    test_labels = test_big["labels"].numpy().astype(np.int64)
    test_sg = test_big["subgroups"].numpy().astype(np.int64)

    # 1. Cascade Temp-Scaled MSP (T fitted strictly on clean Cal_Fit)
    temps = fit_exit_temperatures(fit_logits, fit_labels, casc_depths, cal_subgroups=fit_sg)
    casc_temp_msp_test = compute_temp_scaled_msp_scores(test_logits, temps, casc_depths)

    # 2. Cascade Self-Supervised VoC Deferral (trained on clean Cal_Fit)
    voc_cfg = cfg["voc_gate"]
    gate, _ = train_voc_gate_for_depth(
        cal_logits_l=t_fit["logits"][tiny_d],
        cal_logits_full=cal_fit_big["logits"][big_d],
        cal_hidden_l=t_fit["features"][tiny_d],
        tail_classes=cal_fit_big["dataset_meta"]["tail_classes"],
        cal_labels=cal_fit_big["labels"],
        cal_subgroups=cal_fit_big["subgroups"],
        target_mode="disagreement",
        clean_only=True,
        hidden_dim=int(voc_cfg.get("hidden_dim", 128)),
        dropout=float(voc_cfg.get("dropout", 0.15)),
        epochs=int(voc_cfg.get("epochs", 35)),
        batch_size=int(voc_cfg.get("batch_size", 256)),
        lr=float(voc_cfg.get("lr", 1e-3)),
        weight_decay=float(voc_cfg.get("weight_decay", 1e-3)),
        tail_weight=float(voc_cfg.get("tail_weight", 8.0)),
        use_hidden_features=True,
    )
    x_test = build_voc_input_features(t_test["logits"][tiny_d], t_test["features"][tiny_d], True)
    casc_voc_test = {0: (1.0 - gate.predict_escalate_prob(x_test)).numpy()}

    return {
        "cascade_temp_msp": sweep_router_curve(
            casc_temp_msp_test,
            test_logits,
            test_labels,
            test_sg,
            casc_depths,
            casc_compute,
            thresholds=thresholds,
            sample_weights=test_weights,
        ),
        "cascade_voc": sweep_router_curve(
            casc_voc_test,
            test_logits,
            test_labels,
            test_sg,
            casc_depths,
            casc_compute,
            thresholds=thresholds,
            sample_weights=test_weights,
        ),
    }


def _run_eval_pass(
    tag: str,
    cfg: dict,
    run_dir: Path,
    fig_dir: Path,
    cal_fit: dict,
    cal_crc: dict,
    test: dict,
    temps: Dict[int, float],
    voc_blob: Optional[dict],
    static_pt: Optional[dict],
    cascade_dir: Optional[Path],
    target_c: float,
    crc_weights: Optional[np.ndarray],
    test_weights: Optional[np.ndarray],
) -> dict:
    exit_depths = [int(d) for d in cal_fit["exit_depths"]]
    rel_compute_map = {int(k): float(v) for k, v in cal_fit["relative_compute"].items()}

    crc_logits = _to_numpy_dict(cal_crc["logits"])
    test_logits = _to_numpy_dict(test["logits"])
    crc_labels = cal_crc["labels"].numpy().astype(np.int64)
    crc_sg = cal_crc["subgroups"].numpy().astype(np.int64)
    crc_groups = cal_crc["group_ids"].numpy().astype(np.int64)
    test_labels = test["labels"].numpy().astype(np.int64)
    test_sg = test["subgroups"].numpy().astype(np.int64)
    test_groups = test["group_ids"].numpy().astype(np.int64)

    crc_scores: Dict[str, Dict[int, np.ndarray]] = {
        "msp": compute_msp_scores(crc_logits, exit_depths),
        "entropy": compute_entropy_scores(crc_logits, exit_depths),
        "temp_msp": compute_temp_scaled_msp_scores(crc_logits, temps, exit_depths),
    }
    test_scores: Dict[str, Dict[int, np.ndarray]] = {
        "msp": compute_msp_scores(test_logits, exit_depths),
        "entropy": compute_entropy_scores(test_logits, exit_depths),
        "temp_msp": compute_temp_scaled_msp_scores(test_logits, temps, exit_depths),
        "oracle": compute_oracle_scores(test_logits, exit_depths),
    }

    if voc_blob is not None:
        for v_name in voc_blob["test_scores"]:
            crc_scores[v_name] = _to_numpy_dict(voc_blob["cal_crc_scores"][v_name])
            test_scores[v_name] = _to_numpy_dict(voc_blob["test_scores"][v_name])

    r_cfg = cfg["routing"]
    thresholds = np.linspace(0.0, 1.0001, int(r_cfg.get("num_thresholds", 101)))
    curves: Dict[str, List[Dict[str, float]]] = {}
    for name, sc in test_scores.items():
        curves[name] = sweep_router_curve(
            sc,
            test_logits,
            test_labels,
            test_sg,
            exit_depths,
            rel_compute_map,
            thresholds=thresholds,
            sample_weights=test_weights,
        )

    # Optional 2-stage cascade (`ViT-Tiny -> ViT-Small`)
    if cascade_dir is not None:
        tiny_flops = float(static_pt["avg_compute"]) if (static_pt and "avg_compute" in static_pt) else 0.27
        casc_curves = _evaluate_two_stage_cascade(
            cascade_dir, cal_fit, cal_crc, test, cfg, thresholds, test_weights, tiny_rel_flops=tiny_flops
        )
        if casc_curves:
            curves.update(casc_curves)

    # Strict Split-Conformal Marginal CRC on untouched CLEAN `cal_crc`
    alphas = [float(a) for a in r_cfg.get("conformal_alphas", [0.01, 0.02, 0.05])]
    n_boot = int(r_cfg.get("bootstrap_samples", 500))
    crc_summary: Dict[str, Dict[str, float]] = {}

    crc_routers = ["msp", "temp_msp"]
    if "voc_disagreement_tailw" in crc_scores:
        crc_routers.append("voc_disagreement_tailw")

    print(f"\n=== [{tag}] Exchangeable Marginal CRC (Clean Cal_CRC -> Test) ===")
    print(
        f"{'Router @ alpha':<30} | {'tau':>5} | {'FLOPs':>5} | {'AccDrop':>7} | "
        f"{'TailRec':>7} | {'PTKR (95% CI)':>21} | {'AleatEsc':>8}"
    )
    print("-" * 102)

    fig2_depths_ref = None
    fig2_label_ref = "Temp-Scaled MSP (CRC a=0.02)"
    cluster_floor_logged = False

    for base_router in crc_routers:
        for alpha in alphas:
            res = calibrate_marginal_crc(
                crc_scores[base_router],
                crc_logits,
                exit_depths,
                alpha=alpha,
                cal_labels=crc_labels,
                cal_subgroups=crc_sg,
                cal_group_ids=crc_groups,
                sample_weights=crc_weights,
                loss_mode="consistency",
            )
            if not cluster_floor_logged and res.n_clusters < res.n_cal:
                print(
                    f"[Cluster Conformal Note] Cal_CRC has M={res.n_clusters} unique video clusters -> "
                    f"cluster-exchangeable resolution floor 1/(M+1) = {res.cluster_resolution_floor:.3f} "
                    f"(frame-level CRC shown; cluster-level certification requires alpha >= {res.cluster_resolution_floor:.3f})."
                )
                cluster_floor_logged = True

            depths, preds, probs = route_samples(test_scores[base_router], test_logits, exit_depths, res.tau)
            metrics = evaluate_routed_predictions(
                depths,
                preds,
                probs,
                test_logits,
                test_labels,
                test_sg,
                exit_depths,
                rel_compute_map,
                sample_weights=test_weights,
            )

            def _ptkr_subset(idx: np.ndarray) -> float:
                m_sub = evaluate_routed_predictions(
                    depths[idx],
                    preds[idx],
                    probs[idx],
                    {d: arr[idx] for d, arr in test_logits.items()},
                    test_labels[idx],
                    test_sg[idx],
                    exit_depths,
                    rel_compute_map,
                    sample_weights=None if test_weights is None else test_weights[idx],
                )
                return m_sub["ptkr"]

            ptkr_pt, ptkr_lo, ptkr_hi = bootstrap_metric_ci(
                _ptkr_subset, test_groups, n_bootstrap=n_boot, seed=int(cfg["seed"])
            )
            metrics["tau"] = res.tau
            metrics["cal_crc_bound"] = res.cal_crc_upper_bound
            metrics["n_cal_crc"] = res.n_cal
            metrics["n_cal_clusters"] = res.n_clusters
            metrics["cluster_resolution_floor"] = res.cluster_resolution_floor
            metrics["ptkr_ci_lo"] = ptkr_lo
            metrics["ptkr_ci_hi"] = ptkr_hi

            key = f"{base_router}_a{alpha:.2f}"
            crc_summary[key] = metrics

            if base_router == "temp_msp" and abs(alpha - 0.02) < 1e-6:
                fig2_depths_ref = depths
                fig2_label_ref = f"Temp-Scaled MSP (CRC a={alpha:.2f}, tau={res.tau:.2f})"

            print(
                f"{key:<30} | {res.tau:5.2f} | {metrics['avg_compute']:5.2f} | "
                f"{metrics['acc_drop']*100:+6.2f}% | {metrics['tail_recall']*100:6.2f}% | "
                f"{ptkr_pt*100:5.1f}% [{ptkr_lo*100:4.1f}, {ptkr_hi*100:4.1f}] | "
                f"{metrics['aleatoric_full_rate']*100:7.1f}%"
            )

    # Matched-Compute Comparison + Figure 3 Audit
    audits: Dict[str, Dict[str, float]] = {}
    matched_table: Dict[str, Dict[str, float]] = {}
    ordered_methods = [
        k
        for k in [
            "msp",
            "entropy",
            "temp_msp",
            "voc_prob_only",
            "voc_disagreement",
            "voc_disagreement_tailw",
            "voc_rescue_tailw",
            "cascade_temp_msp",
            "cascade_voc",
            "oracle",
        ]
        if k in curves
    ]

    print(f"\n=== [{tag}] Matched-Compute Comparison (Target ~ {target_c:.2f} FLOPs) ===")
    print(
        f"{'Router':<24} | {'FLOPs':>5} | {'Overall':>7} | {'TailRec':>7} | "
        f"{'PTKR':>6} | {'RTER':>6} | {'AleatEsc':>8}"
    )
    print("-" * 82)
    for name in ordered_methods:
        row = _find_closest_compute_row(curves[name], target_c)
        matched_table[name] = row
        if name in test_scores and name != "oracle":
            depths, _, _ = route_samples(test_scores[name], test_logits, exit_depths, row["threshold"])
            audits[name] = compute_four_outcome_audit(
                depths, test_logits, test_labels, test_sg, exit_depths
            )
        print(
            f"{name:<24} | {row['avg_compute']:5.2f} | {row['overall_acc']*100:6.2f}% | "
            f"{row['tail_recall']*100:6.2f}% | {row['ptkr']*100:5.1f}% | "
            f"{row['rter']*100:5.1f}% | {row['aleatoric_full_rate']*100:7.1f}%"
        )

    suffix = "" if tag == "balanced" else f"_{tag}"
    ds_title = f"{cfg['dataset']['name'].upper().replace('_', '-')} ({tag})"
    plot_fig1_hidden_collapse_frontier(
        curves=curves,
        crc_points=crc_summary,
        out_stem=fig_dir / f"fig1_compute_frontier{suffix}",
        dataset_title=ds_title,
        static_tiny_point=static_pt if tag == "balanced" else None,
    )

    if tag == "balanced":
        if fig2_depths_ref is None:
            ref_row = _find_closest_compute_row(curves["temp_msp"], target_c)
            fig2_depths_ref, _, _ = route_samples(
                test_scores["temp_msp"], test_logits, exit_depths, ref_row["threshold"]
            )
        plot_fig2_stratified_depth_and_confidence(
            shallow_msp=test_scores["temp_msp"][exit_depths[0]],
            chosen_depths=fig2_depths_ref,
            subgroups=test_sg,
            exit_depths=exit_depths,
            out_stem=fig_dir / "fig2_stratified_depth_and_confidence",
            router_label=fig2_label_ref,
        )
        plot_fig3_four_outcome_audit(
            audits_by_method=audits,
            out_stem=fig_dir / "fig3_four_outcome_audit",
            target_compute=target_c,
        )

    return {
        "eval_mode": tag,
        "temperatures_clean_cal_fit": {str(k): v for k, v in temps.items()},
        "crc_operating_points": crc_summary,
        "matched_compute_summary": matched_table,
        "four_outcome_audits": audits,
        "static_baseline": static_pt,
        "curves": curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free routing evaluation + Cascade + LT prevalence.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run dir with cache_cal_fit/cal_crc/test.pt.")
    parser.add_argument("--static-baseline", type=str, default=None, help="Optional static_baseline.json.")
    parser.add_argument(
        "--cascade-dir",
        type=str,
        default=None,
        help="Optional ViT-Tiny run dir (with cached logits) to evaluate 2-stage cascade ViT-Tiny -> ViT-Small.",
    )
    parser.add_argument("--target-audit-compute", type=float, default=0.50, help="Matched compute budget for Fig 3.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    run_dir = Path(args.run_dir)
    fig_dir = ensure_dir(run_dir / "figures")

    cal_fit = torch.load(run_dir / "cache_cal_fit.pt", map_location="cpu", weights_only=False)
    cal_crc = torch.load(run_dir / "cache_cal_crc.pt", map_location="cpu", weights_only=False)
    test = torch.load(run_dir / "cache_test.pt", map_location="cpu", weights_only=False)

    exit_depths = [int(d) for d in cal_fit["exit_depths"]]

    # 1. Fit per-exit temperatures strictly on CLEAN `cal_fit` (excludes SUBGROUP_ALEATORIC!)
    temps = fit_exit_temperatures(
        _to_numpy_dict(cal_fit["logits"]),
        cal_fit["labels"].numpy().astype(np.int64),
        exit_depths,
        cal_subgroups=cal_fit["subgroups"].numpy().astype(np.int64),
    )
    print(f"[Temp Scaling fitted strictly on clean Cal_Fit] { {d: round(t, 3) for d, t in temps.items()} }")

    voc_blob = None
    voc_path = run_dir / "voc_scores.pt"
    if voc_path.exists():
        voc_blob = torch.load(voc_path, map_location="cpu", weights_only=False)
        print(
            f"[Loaded VoC scores] variants={list(voc_blob['test_scores'].keys())} | "
            f"clean_only={voc_blob.get('clean_only')}"
        )

    static_pt = None
    if args.static_baseline and Path(args.static_baseline).exists():
        with open(args.static_baseline, "r", encoding="utf-8") as f:
            static_pt = json.load(f)

    cascade_dir = Path(args.cascade_dir) if args.cascade_dir else None

    # Pass 1: Standard (balanced on CIFAR-100 / natural on Kvasir-Capsule)
    rep_bal = _run_eval_pass(
        "balanced",
        cfg,
        run_dir,
        fig_dir,
        cal_fit,
        cal_crc,
        test,
        temps,
        voc_blob,
        static_pt,
        cascade_dir,
        float(args.target_audit_compute),
        crc_weights=None,
        test_weights=None,
    )
    save_json(rep_bal, run_dir / "routing_report.json")

    # Pass 2 (Track A CIFAR-100-LT): Realistic Long-Tail Prevalence Evaluation (Tail ~3.4%, matching rho=100!)
    if cfg["dataset"]["name"].lower() == "cifar100_lt":
        class_counts = cal_fit["dataset_meta"]["class_counts"]
        crc_w_lt = compute_lt_prevalence_weights(
            cal_crc["labels"].numpy().astype(np.int64),
            cal_crc["subgroups"].numpy().astype(np.int64),
            class_counts,
        )
        test_w_lt = compute_lt_prevalence_weights(
            test["labels"].numpy().astype(np.int64),
            test["subgroups"].numpy().astype(np.int64),
            class_counts,
        )
        rep_lt = _run_eval_pass(
            "lt_prevalence",
            cfg,
            run_dir,
            fig_dir,
            cal_fit,
            cal_crc,
            test,
            temps,
            voc_blob,
            static_pt,
            cascade_dir,
            float(args.target_audit_compute),
            crc_weights=crc_w_lt,
            test_weights=test_w_lt,
        )
        save_json(rep_lt, run_dir / "routing_report_lt_prevalence.json")

    print(f"\nSaved leak-free routing reports and figures to: {run_dir}")


if __name__ == "__main__":
    main()
