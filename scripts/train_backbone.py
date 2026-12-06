#!/usr/bin/env python3
"""Train a multi-exit (or static compute-floor) backbone for Track A or Track B.

Supports:
  - Regime A (`frozen`): fine-tune full trunk -> freeze trunk -> train intermediate exit heads
  - Regime B (`joint`):  train trunk + all exits jointly with depth-weighted loss
  - Static (`static`):   train full depth only (e.g., vit_tiny_patch16_224 static compute floor)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import SUBGROUP_ALEATORIC, SUBGROUP_HEAD, SUBGROUP_TAIL, build_dataloaders
from src.models import LogitAdjustedCrossEntropy, build_model
from src.utils import (
    describe_hardware,
    ensure_dir,
    load_config,
    resolve_device_and_amp,
    save_checkpoint,
    save_json,
    set_seed,
)


def make_criterion(cfg: dict, class_counts: List[int]) -> nn.Module:
    loss_type = cfg["training"].get("loss_type", "logit_adjusted")
    if loss_type == "logit_adjusted":
        tau = float(cfg["training"].get("logit_adjust_tau", 1.0))
        return LogitAdjustedCrossEntropy(class_counts=class_counts, tau=tau)
    if loss_type == "ce":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unsupported loss_type: {loss_type}")


def make_cosine_scheduler(optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch - warmup_epochs) / float(max(total_epochs - warmup_epochs, 1))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_exits(
    model: nn.Module,
    loader,
    device: torch.device,
    amp_dtype,
    exit_depths: List[int],
) -> Dict[int, Dict[str, float]]:
    model.eval()
    preds_by_d: Dict[int, List[np.ndarray]] = {d: [] for d in exit_depths}
    labels_all: List[np.ndarray] = []
    subgroups_all: List[np.ndarray] = []

    for x, y, sg, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(x, return_features=False)["logits"]
        for d in exit_depths:
            preds_by_d[d].append(out[d].argmax(dim=-1).cpu().numpy())
        labels_all.append(y.numpy())
        subgroups_all.append(sg.numpy())

    y_np = np.concatenate(labels_all)
    sg_np = np.concatenate(subgroups_all)
    clean_mask = (y_np >= 0) & (sg_np != SUBGROUP_ALEATORIC)
    head_mask = (y_np >= 0) & (sg_np == SUBGROUP_HEAD)
    tail_mask = (y_np >= 0) & (sg_np == SUBGROUP_TAIL)

    stats: Dict[int, Dict[str, float]] = {}
    for d in exit_depths:
        p = np.concatenate(preds_by_d[d])
        stats[d] = {
            "overall_acc": float(np.mean(p[clean_mask] == y_np[clean_mask])) if np.any(clean_mask) else float("nan"),
            "head_recall": float(np.mean(p[head_mask] == y_np[head_mask])) if np.any(head_mask) else float("nan"),
            "tail_recall": float(np.mean(p[tail_mask] == y_np[tail_mask])) if np.any(tail_mask) else float("nan"),
        }
    return stats


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_dtype,
    active_depths: List[int],
    depth_weights: Dict[int, float],
    grad_clip: float,
    desc: str,
) -> float:
    model.train()
    running_loss = 0.0
    total_n = 0

    for x, y, _, _ in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            logits_dict = model(x, return_features=False)["logits"]
            loss = sum(depth_weights[d] * criterion(logits_dict[d], y) for d in active_depths)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        running_loss += float(loss.item()) * len(y)
        total_n += len(y)

    return running_loss / max(total_n, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-exit or static baseline backbone.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory (e.g. Drive path).")
    parser.add_argument("--data-root", type=str, default=None, help="Override dataset.data_root.")
    parser.add_argument("--metadata-csv", type=str, default=None, help="Override dataset.metadata_csv.")
    parser.add_argument("--backbone", type=str, default=None, help="Override backbone name.")
    parser.add_argument("--regime", type=str, default=None, choices=["frozen", "joint", "static"])
    parser.add_argument("--loss-type", type=str, default=None, choices=["logit_adjusted", "ce"])
    parser.add_argument("--epochs-trunk", type=int, default=None)
    parser.add_argument("--epochs-exits", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None, help="Custom subfolder name under output_dir.")
    args = parser.parse_args()

    overrides = {
        "output_dir": args.output_dir,
        "dataset.data_root": args.data_root,
        "dataset.metadata_csv": args.metadata_csv,
        "model.backbone": args.backbone,
        "model.regime": args.regime,
        "training.loss_type": args.loss_type,
        "training.epochs_trunk": args.epochs_trunk,
        "training.epochs_exits": args.epochs_exits,
        "training.batch_size": args.batch_size,
        "seed": args.seed,
    }
    cfg = load_config(args.config, overrides=overrides)

    # Auto-align exit_depths when overriding to convnext_tiny
    if cfg["model"]["backbone"].startswith("convnext_") and max(cfg["model"]["exit_depths"]) > 4:
        cfg["model"]["exit_depths"] = [1, 2, 3, 4]

    set_seed(int(cfg["seed"]))
    device, amp_dtype = resolve_device_and_amp(cfg["training"].get("amp_dtype", "auto"))
    hw = describe_hardware()
    print(f"[Hardware] {hw} | AMP dtype: {amp_dtype}")

    train_loader, cal_loader, test_loader, meta = build_dataloaders(cfg)
    num_classes = int(meta["num_classes"])
    print(f"[Dataset] {meta['dataset_name']} | classes={num_classes} | sizes={meta['sizes']}")

    model = build_model(cfg, num_classes=num_classes).to(device)
    exit_depths = list(model.exit_depths)
    final_depth = exit_depths[-1]
    regime = cfg["model"]["regime"]
    loss_type = cfg["training"]["loss_type"]

    run_name = args.run_name or f"{cfg['model']['backbone']}_{regime}_{loss_type}_seed{cfg['seed']}"
    run_dir = ensure_dir(Path(cfg["output_dir"]) / run_name)
    ckpt_path = run_dir / "checkpoint.pt"

    criterion = make_criterion(cfg, meta["class_counts"]).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    tr_cfg = cfg["training"]
    grad_clip = float(tr_cfg.get("grad_clip_norm", 1.0))

    history = {"trunk": [], "exits": []}

    if regime in {"frozen", "static"}:
        # Phase 1: Train full backbone f_L
        model.unfreeze_all()
        epochs_trunk = int(tr_cfg["epochs_trunk"])
        opt = torch.optim.AdamW(
            model.backbone.parameters(),
            lr=float(tr_cfg["lr_trunk"]),
            weight_decay=float(tr_cfg["weight_decay"]),
        )
        sched = make_cosine_scheduler(opt, epochs_trunk, int(tr_cfg.get("warmup_epochs", 2)))
        best_tail = -1.0

        for ep in range(1, epochs_trunk + 1):
            loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                opt,
                scaler,
                device,
                amp_dtype,
                active_depths=[final_depth],
                depth_weights={final_depth: 1.0},
                grad_clip=grad_clip,
                desc=f"Trunk Ep {ep}/{epochs_trunk}",
            )
            sched.step()
            val_stats = evaluate_exits(model, cal_loader, device, amp_dtype, [final_depth])[final_depth]
            print(
                f"[Trunk Ep {ep:02d}/{epochs_trunk}] loss={loss:.4f} | "
                f"cal_acc={val_stats['overall_acc']*100:.2f}% | "
                f"head={val_stats['head_recall']*100:.2f}% | "
                f"tail={val_stats['tail_recall']*100:.2f}%"
            )
            history["trunk"].append({"epoch": ep, "loss": loss, **val_stats})
            score = val_stats["tail_recall"] if not math.isnan(val_stats["tail_recall"]) else val_stats["overall_acc"]
            if score >= best_tail:
                best_tail = score
                save_checkpoint(
                    {
                        "model_state": model.state_dict(),
                        "cfg": cfg,
                        "dataset_meta": meta,
                        "exit_depths": exit_depths,
                        "relative_compute": model.relative_compute,
                    },
                    ckpt_path,
                )

        # Reload best full-depth trunk before Phase 2
        best_state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state"])

        if regime == "frozen" and len(exit_depths) > 1:
            # Phase 2: Freeze trunk, train intermediate exit heads
            model.freeze_trunk()
            inter_depths = exit_depths[:-1]
            epochs_exits = int(tr_cfg["epochs_exits"])
            opt_e = torch.optim.AdamW(
                model.intermediate_heads.parameters(),
                lr=float(tr_cfg["lr_exits"]),
                weight_decay=float(tr_cfg["weight_decay"]),
            )
            sched_e = make_cosine_scheduler(opt_e, epochs_exits, 1)
            weights_e = {d: 1.0 / len(inter_depths) for d in inter_depths}

            for ep in range(1, epochs_exits + 1):
                loss = train_one_epoch(
                    model,
                    train_loader,
                    criterion,
                    opt_e,
                    scaler,
                    device,
                    amp_dtype,
                    active_depths=inter_depths,
                    depth_weights=weights_e,
                    grad_clip=grad_clip,
                    desc=f"Exits Ep {ep}/{epochs_exits}",
                )
                sched_e.step()
                val_all = evaluate_exits(model, cal_loader, device, amp_dtype, exit_depths)
                summary_str = " | ".join(
                    f"d={d}: acc={val_all[d]['overall_acc']*100:.1f}%/tail={val_all[d]['tail_recall']*100:.1f}%"
                    for d in exit_depths
                )
                print(f"[Exits Ep {ep:02d}/{epochs_exits}] loss={loss:.4f} | {summary_str}")
                history["exits"].append({"epoch": ep, "loss": loss, "val": val_all})

            save_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "cfg": cfg,
                    "dataset_meta": meta,
                    "exit_depths": exit_depths,
                    "relative_compute": model.relative_compute,
                },
                ckpt_path,
            )

    elif regime == "joint":
        model.unfreeze_all()
        epochs_joint = int(tr_cfg["epochs_trunk"])
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=float(tr_cfg["lr_trunk"]),
            weight_decay=float(tr_cfg["weight_decay"]),
        )
        sched = make_cosine_scheduler(opt, epochs_joint, int(tr_cfg.get("warmup_epochs", 2)))
        w_sum = sum(float(d) / float(final_depth) for d in exit_depths)
        depth_weights = {d: (float(d) / float(final_depth)) / w_sum for d in exit_depths}
        best_tail = -1.0

        for ep in range(1, epochs_joint + 1):
            loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                opt,
                scaler,
                device,
                amp_dtype,
                active_depths=exit_depths,
                depth_weights=depth_weights,
                grad_clip=grad_clip,
                desc=f"Joint Ep {ep}/{epochs_joint}",
            )
            sched.step()
            val_all = evaluate_exits(model, cal_loader, device, amp_dtype, exit_depths)
            summary_str = " | ".join(
                f"d={d}: acc={val_all[d]['overall_acc']*100:.1f}%/tail={val_all[d]['tail_recall']*100:.1f}%"
                for d in exit_depths
            )
            print(f"[Joint Ep {ep:02d}/{epochs_joint}] loss={loss:.4f} | {summary_str}")
            history["trunk"].append({"epoch": ep, "loss": loss, "val": val_all})
            full_s = val_all[final_depth]
            score = full_s["tail_recall"] if not math.isnan(full_s["tail_recall"]) else full_s["overall_acc"]
            if score >= best_tail:
                best_tail = score
                save_checkpoint(
                    {
                        "model_state": model.state_dict(),
                        "cfg": cfg,
                        "dataset_meta": meta,
                        "exit_depths": exit_depths,
                        "relative_compute": model.relative_compute,
                    },
                    ckpt_path,
                )

    # Final Test-set sanity readout per fixed exit depth
    best_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state"])
    eval_depths = [final_depth] if regime == "static" else exit_depths
    test_stats = evaluate_exits(model, test_loader, device, amp_dtype, eval_depths)
    print("\n[Final Fixed-Exit Test Readout]")
    for d in eval_depths:
        s = test_stats[d]
        print(
            f"  Exit {d:2d} (compute={model.relative_compute[d]:.2f}): "
            f"overall={s['overall_acc']*100:.2f}% | head={s['head_recall']*100:.2f}% | tail={s['tail_recall']*100:.2f}%"
        )

    save_json(
        {
            "run_name": run_name,
            "hardware": hw,
            "cfg": cfg,
            "dataset_meta": meta,
            "test_fixed_exit_stats": {str(k): v for k, v in test_stats.items()},
            "history": history,
        },
        run_dir / "train_summary.json",
    )

    if regime == "static":
        # Approximate FLOP ratio vs ViT-Small (ViT-Tiny ~ 1.26 GFLOPs vs ViT-Small ~ 4.61 GFLOPs -> ~0.27)
        rel_flops = 0.27 if "tiny" in cfg["model"]["backbone"] else 1.0
        full_t = test_stats[final_depth]
        save_json(
            {
                "backbone": cfg["model"]["backbone"],
                "avg_compute": rel_flops,
                "overall_acc": full_t["overall_acc"],
                "head_recall": full_t["head_recall"],
                "tail_recall": full_t["tail_recall"],
                "ptkr": None,
            },
            run_dir / "static_baseline.json",
        )
    print(f"\nSaved checkpoint and summary to: {run_dir}")


if __name__ == "__main__":
    main()
