#!/usr/bin/env python3
"""Cache Cal_Fit, Cal_CRC, and Test features/logits in one pass per split.

Works for BOTH multi-exit backbones (`frozen` / `joint`) AND static models (`vit_tiny`,
so the 2-stage model cascade `ViT-Tiny -> ViT-Small` can be evaluated apples-to-apples!).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import build_dataloaders
from src.models import build_model
from src.utils import resolve_device_and_amp, save_checkpoint, set_seed


@torch.no_grad()
def extract_split_cache(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    amp_dtype,
    exit_depths: List[int],
    desc: str,
) -> Dict[str, object]:
    model.eval()
    logits_buf: Dict[int, List[torch.Tensor]] = {d: [] for d in exit_depths}
    feats_buf: Dict[int, List[torch.Tensor]] = {d: [] for d in exit_depths}
    labels_buf: List[torch.Tensor] = []
    subgroups_buf: List[torch.Tensor] = []
    groups_buf: List[torch.Tensor] = []

    for x, y, sg, gid in tqdm(loader, desc=desc):
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(x, return_features=True)
        for d in exit_depths:
            logits_buf[d].append(out["logits"][d].float().cpu())
            feats_buf[d].append(out["features"][d].half().cpu())
        labels_buf.append(y.long().cpu())
        subgroups_buf.append(sg.long().cpu())
        groups_buf.append(gid.long().cpu())

    return {
        "logits": {d: torch.cat(logits_buf[d], dim=0) for d in exit_depths},
        "features": {d: torch.cat(feats_buf[d], dim=0) for d in exit_depths},
        "labels": torch.cat(labels_buf, dim=0),
        "subgroups": torch.cat(subgroups_buf, dim=0),
        "group_ids": torch.cat(groups_buf, dim=0),
        "exit_depths": exit_depths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache Cal_Fit, Cal_CRC, and Test logits/features.")
    parser.add_argument("--run-dir", type=str, required=True, help="Run directory containing checkpoint.pt.")
    parser.add_argument("--checkpoint-name", type=str, default="checkpoint.pt", help="e.g. checkpoint.pt or checkpoint_last.pt")
    parser.add_argument("--data-root", type=str, default=None, help="Optional override for dataset.data_root.")
    parser.add_argument("--metadata-csv", type=str, default=None, help="Optional override for Kvasir metadata.csv.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_path = run_dir / args.checkpoint_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    if args.data_root:
        cfg["dataset"]["data_root"] = args.data_root
    if args.metadata_csv:
        cfg["dataset"]["metadata_csv"] = args.metadata_csv

    set_seed(int(cfg["seed"]))
    device, amp_dtype = resolve_device_and_amp(cfg["training"].get("amp_dtype", "auto"))

    loaders, meta = build_dataloaders(cfg)
    model = build_model(cfg, num_classes=int(meta["num_classes"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    exit_depths = [int(d) for d in ckpt.get("exit_depths", model.exit_depths)]

    for split_name in ("cal_fit", "cal_crc", "test"):
        cache = extract_split_cache(
            model, loaders[split_name], device, amp_dtype, exit_depths, desc=f"Caching {split_name}"
        )
        cache["relative_compute"] = model.relative_compute
        cache["dataset_meta"] = meta
        cache["selected_epoch_trunk"] = ckpt.get("selected_epoch_trunk")
        cache["selected_epoch_exits"] = ckpt.get("selected_epoch_exits")
        save_checkpoint(cache, run_dir / f"cache_{split_name}.pt")
        print(f"Saved cache_{split_name}.pt ({len(cache['labels'])} samples)")


if __name__ == "__main__":
    main()
