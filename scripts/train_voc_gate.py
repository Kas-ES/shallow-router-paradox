#!/usr/bin/env python3
"""Train leak-free VoC routing gates & full ablation suite strictly on `cache_cal_fit.pt`.

Trains 4 clean variants (never touching `cache_cal_crc.pt` or `cache_test.pt`, and by default
excluding any corrupted probe images so the gate cannot memorize test corruptions):
  1. `voc_disagreement`        (self-supervised: 1[y_hat_l != y_hat_L], zero labels)
  2. `voc_disagreement_tailw`  (self-supervised + asymmetric weight when y_hat_L in tail)
  3. `voc_rescue_tailw`        (supervised counterfactual error rescue on clean Cal_Fit)
  4. `voc_prob_only`           (ablation: self-supervised disagreement using [p_l, margin, H] only)

Exports exit-safety scores s_l(x) = 1 - P(escalate) for `cal_crc` (so valid split-conformal
CRC can be run on VoC gates!) and `test`.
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
    parser = argparse.ArgumentParser(description="Train leak-free VoC gates + ablations on cache_cal_fit.pt.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run dir with cache_cal_fit/cal_crc/test.pt.")
    parser.add_argument("--tail-weight", type=float, default=None, help="Override asymmetric tail weight.")
    parser.add_argument(
        "--include-cal-corruptions",
        action="store_true",
        help="Optional ablation: allow Cal_Fit gaussian_noise probes during VoC training (Test remains unseen blur/fog).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    device, _ = resolve_device_and_amp("none")

    run_dir = Path(args.run_dir)
    cal_fit = torch.load(run_dir / "cache_cal_fit.pt", map_location="cpu", weights_only=False)
    cal_crc = torch.load(run_dir / "cache_cal_crc.pt", map_location="cpu", weights_only=False)
    test = torch.load(run_dir / "cache_test.pt", map_location="cpu", weights_only=False)

    exit_depths = [int(d) for d in cal_fit["exit_depths"]]
    final_depth = exit_depths[-1]
    tail_classes = cal_fit["dataset_meta"]["tail_classes"]

    voc_cfg = cfg["voc_gate"]
    asym_weight = float(args.tail_weight if args.tail_weight is not None else voc_cfg.get("tail_weight", 8.0))
    clean_only = not args.include_cal_corruptions

    # Full diagnostic ablation suite
    variant_specs = {
        "voc_disagreement": {"target_mode": "disagreement", "tail_weight": 1.0, "use_hidden": True},
        "voc_disagreement_tailw": {"target_mode": "disagreement", "tail_weight": asym_weight, "use_hidden": True},
        "voc_rescue_tailw": {"target_mode": "voc_rescue", "tail_weight": asym_weight, "use_hidden": True},
        "voc_prob_only": {"target_mode": "disagreement", "tail_weight": asym_weight, "use_hidden": False},
    }

    crc_scores: Dict[str, Dict[int, torch.Tensor]] = {}
    test_scores: Dict[str, Dict[int, torch.Tensor]] = {}
    all_states: Dict[str, Dict[int, dict]] = {}
    all_stats: Dict[str, Dict[str, dict]] = {}

    for var_name, spec in variant_specs.items():
        crc_scores[var_name] = {}
        test_scores[var_name] = {}
        all_states[var_name] = {}
        all_stats[var_name] = {}
        print(
            f"\n[Training {var_name}] mode={spec['target_mode']} | tw={spec['tail_weight']} "
            f"| use_hidden={spec['use_hidden']} | clean_only={clean_only}"
        )

        for d in exit_depths[:-1]:
            gate, stats = train_voc_gate_for_depth(
                cal_logits_l=cal_fit["logits"][d],
                cal_logits_full=cal_fit["logits"][final_depth],
                cal_hidden_l=cal_fit["features"][d],
                tail_classes=tail_classes,
                cal_labels=cal_fit["labels"],
                cal_subgroups=cal_fit["subgroups"],
                target_mode=spec["target_mode"],
                clean_only=clean_only,
                hidden_dim=int(voc_cfg.get("hidden_dim", 128)),
                dropout=float(voc_cfg.get("dropout", 0.15)),
                epochs=int(voc_cfg.get("epochs", 35)),
                batch_size=int(voc_cfg.get("batch_size", 256)),
                lr=float(voc_cfg.get("lr", 1e-3)),
                weight_decay=float(voc_cfg.get("weight_decay", 1e-3)),
                tail_weight=float(spec["tail_weight"]),
                use_hidden_features=bool(spec["use_hidden"]),
                device=device,
            )

            x_crc = build_voc_input_features(cal_crc["logits"][d], cal_crc["features"][d], bool(spec["use_hidden"])).to(device)
            x_test = build_voc_input_features(test["logits"][d], test["features"][d], bool(spec["use_hidden"])).to(device)

            crc_scores[var_name][d] = (1.0 - gate.predict_escalate_prob(x_crc)).cpu()
            test_scores[var_name][d] = (1.0 - gate.predict_escalate_prob(x_test)).cpu()
            all_states[var_name][d] = gate.cpu().state_dict()
            all_stats[var_name][str(d)] = stats
            print(f"  Exit {d:2d}: {stats}")

    save_checkpoint(
        {
            "cal_crc_scores": crc_scores,
            "test_scores": test_scores,
            "clean_only": clean_only,
            "tail_weight": asym_weight,
        },
        run_dir / "voc_scores.pt",
    )
    save_checkpoint(all_states, run_dir / "voc_gates.pt")
    save_json(all_stats, run_dir / "voc_train_stats.json")
    print(f"\nSaved leak-free VoC scores (Cal_CRC & Test) and ablation stats to {run_dir}")


if __name__ == "__main__":
    main()
