#!/usr/bin/env python3
"""Day 6: Train lightweight Counterfactual Value-of-Compute (VoC) gates on cached Cal features.

Trains both:
  1. `voc_unweighted`    (tail_weight=1.0)
  2. `voc_tail_weighted` (tail_weight from config, e.g., 8.0 or 10.0)
and exports exit-safety scores s_l(x) = 1 - P(escalate | h_l, p_l) for Cal & Test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.voc_gate import build_voc_input_features, train_voc_gate_for_depth
from src.utils import load_config, resolve_device_and_amp, save_checkpoint, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoC disagreement gates on cached Cal features.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run dir with cache_cal.pt & cache_test.pt.")
    parser.add_argument("--tail-weight", type=float, default=None, help="Override asymmetric tail weight.")
    parser.add_argument(
        "--target-mode",
        type=str,
        default="voc_rescue",
        choices=["voc_rescue", "disagreement"],
        help="voc_rescue = 1[y_hat_l != y & y_hat_L == y] (suppresses aleatoric noise); disagreement = self-supervised.",
    )
    parser.add_argument(
        "--no-hidden-features",
        action="store_true",
        help="Ablation: feed only [p_l, margin, H(p_l)] without h_l.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device, _ = resolve_device_and_amp("none")  # MLP gate trains in fp32 in seconds

    run_dir = Path(args.run_dir)
    cal = torch.load(run_dir / "cache_cal.pt", map_location="cpu", weights_only=False)
    test = torch.load(run_dir / "cache_test.pt", map_location="cpu", weights_only=False)

    exit_depths = list(cal["exit_depths"])
    final_depth = exit_depths[-1]
    tail_classes = cal["dataset_meta"]["tail_classes"]

    voc_cfg = cfg["voc_gate"]
    use_hidden = (not args.no_hidden_features) and bool(voc_cfg.get("use_hidden_features", True))
    asym_weight = float(args.tail_weight if args.tail_weight is not None else voc_cfg.get("tail_weight", 8.0))

    variants = {
        "voc_unweighted": 1.0,
        "voc_tail_weighted": asym_weight,
    }

    all_cal_scores: Dict[str, Dict[int, torch.Tensor]] = {}
    all_test_scores: Dict[str, Dict[int, torch.Tensor]] = {}
    all_states: Dict[str, Dict[int, dict]] = {}
    all_stats: Dict[str, Dict[str, dict]] = {}

    for var_name, tw in variants.items():
        all_cal_scores[var_name] = {}
        all_test_scores[var_name] = {}
        all_states[var_name] = {}
        all_stats[var_name] = {}
        print(f"\n[Training {var_name}] tail_weight={tw} | use_hidden={use_hidden}")

        for d in exit_depths[:-1]:
            gate, stats = train_voc_gate_for_depth(
                cal_logits_l=cal["logits"][d],
                cal_logits_full=cal["logits"][final_depth],
                cal_hidden_l=cal["features"][d],
                tail_classes=tail_classes,
                cal_labels=cal["labels"],
                target_mode=args.target_mode,
                hidden_dim=int(voc_cfg.get("hidden_dim", 128)),
                dropout=float(voc_cfg.get("dropout", 0.1)),
                epochs=int(voc_cfg.get("epochs", 40)),
                batch_size=int(voc_cfg.get("batch_size", 256)),
                lr=float(voc_cfg.get("lr", 1e-3)),
                weight_decay=float(voc_cfg.get("weight_decay", 1e-4)),
                tail_weight=tw,
                use_hidden_features=use_hidden,
                device=device,
            )

            # Convert escalation prob q_l -> exit-safety score s_l = 1 - q_l in [0, 1]
            x_cal = build_voc_input_features(cal["logits"][d], cal["features"][d], use_hidden).to(device)
            x_test = build_voc_input_features(test["logits"][d], test["features"][d], use_hidden).to(device)
            s_cal = (1.0 - gate.predict_escalate_prob(x_cal)).cpu()
            s_test = (1.0 - gate.predict_escalate_prob(x_test)).cpu()

            all_cal_scores[var_name][d] = s_cal
            all_test_scores[var_name][d] = s_test
            all_states[var_name][d] = gate.cpu().state_dict()
            all_stats[var_name][str(d)] = stats
            print(f"  Exit {d:2d}: {stats}")

    suffix = "" if use_hidden else "_no_hidden"
    save_checkpoint(
        {
            "cal_scores": all_cal_scores,
            "test_scores": all_test_scores,
            "use_hidden_features": use_hidden,
            "tail_weight": asym_weight,
        },
        run_dir / f"voc_scores{suffix}.pt",
    )
    save_checkpoint(all_states, run_dir / f"voc_gates{suffix}.pt")
    save_json(all_stats, run_dir / f"voc_train_stats{suffix}.json")
    print(f"\nSaved VoC scores and gates to {run_dir}")


if __name__ == "__main__":
    main()
