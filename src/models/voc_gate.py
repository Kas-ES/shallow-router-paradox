"""Counterfactual Value-of-Compute (VoC) Routing Gate with Leak-Free Training & Ablations.

Key methodological safeguards:
  - By default (`clean_only=True`), excludes all aleatoric probe samples (`subgroups == 3`)
    during gate training so the gate CANNOT cheat as an in-distribution blur/artifact detector.
  - Supports both:
      1. `disagreement` (purely self-supervised: z_l = 1[y_hat_l != y_hat_L], zero labels!)
      2. `voc_rescue`   (supervised counterfactual error rescue on clean Cal_Fit)
  - Supports `use_hidden_features=False` ablation ([p_l, max_p, margin, H(p_l)] only).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SUBGROUP_ALEATORIC = 3


def build_voc_input_features(
    logits_l: torch.Tensor,
    hidden_l: Optional[torch.Tensor] = None,
    use_hidden_features: bool = True,
) -> torch.Tensor:
    """Assemble lightweight input vector for the VoC gate at exit depth l."""
    probs = F.softmax(logits_l.float(), dim=-1)
    num_classes = probs.shape[-1]
    top2 = torch.topk(probs, k=min(2, num_classes), dim=-1).values
    max_p = top2[:, 0:1]
    margin = (top2[:, 0:1] - top2[:, 1:2]) if num_classes >= 2 else max_p
    entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum(dim=-1, keepdim=True) / math.log(
        max(num_classes, 2)
    )

    parts = [probs, max_p, margin, entropy]
    if use_hidden_features and hidden_l is not None:
        parts.append(hidden_l.float())
    return torch.cat(parts, dim=-1)


class VoCGateMLP(nn.Module):
    """Lightweight 2-layer MLP predicting escalation probability q_l in [0, 1]."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, max(hidden_dim // 2, 16)),
            nn.GELU(),
            nn.Linear(max(hidden_dim // 2, 16), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def predict_escalate_prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def train_voc_gate_for_depth(
    cal_logits_l: torch.Tensor,
    cal_logits_full: torch.Tensor,
    cal_hidden_l: Optional[torch.Tensor],
    tail_classes: Sequence[int],
    cal_labels: Optional[torch.Tensor] = None,
    cal_subgroups: Optional[torch.Tensor] = None,
    *,
    target_mode: str = "disagreement",
    clean_only: bool = True,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    tail_weight: float = 8.0,
    use_hidden_features: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Tuple[VoCGateMLP, Dict[str, object]]:
    """Train a VoC routing gate strictly on `cal_fit` (filtered to clean samples by default)."""
    n_total = len(cal_logits_l)
    keep = torch.ones(n_total, dtype=torch.bool)
    if clean_only:
        if cal_subgroups is not None:
            keep &= cal_subgroups.long() != SUBGROUP_ALEATORIC
        if cal_labels is not None:
            keep &= cal_labels.long() >= 0

    z_l = cal_logits_l[keep]
    z_full = cal_logits_full[keep]
    h_l = cal_hidden_l[keep] if cal_hidden_l is not None else None
    y_kept = cal_labels[keep] if cal_labels is not None else None

    x_all = build_voc_input_features(z_l, h_l, use_hidden_features=use_hidden_features)
    pred_l = z_l.argmax(dim=-1)
    pred_full = z_full.argmax(dim=-1)

    if target_mode == "disagreement":
        # Purely self-supervised: requires zero ground-truth labels
        target = (pred_l != pred_full).float()
        tail_ref = pred_full
    elif target_mode == "voc_rescue":
        if y_kept is None:
            raise ValueError("cal_labels required for target_mode='voc_rescue'")
        y = y_kept.long()
        labeled = y >= 0
        target = (labeled & (pred_l != y) & (pred_full == y)).float()
        tail_ref = y
    else:
        raise ValueError(f"Unsupported target_mode={target_mode}")

    tail_set = set(int(c) for c in tail_classes)
    is_tail = torch.tensor(
        [1.0 if int(c) in tail_set else 0.0 for c in tail_ref.tolist()], dtype=torch.float32
    )
    sample_weights = torch.ones_like(target)
    sample_weights = torch.where(
        (target > 0.5) & (is_tail > 0.5),
        torch.full_like(sample_weights, float(tail_weight)),
        sample_weights,
    )

    pos_rate = float(target.mean().item())
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-3)], device=device).clamp(max=10.0)

    ds = TensorDataset(x_all, target, sample_weights)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    gate = VoCGateMLP(input_dim=x_all.shape[-1], hidden_dim=hidden_dim, dropout=dropout).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=weight_decay)

    gate.train()
    last_loss = 0.0
    for _ in range(epochs):
        total_loss = 0.0
        total_n = 0
        for xb, zb, wb in loader:
            xb, zb, wb = xb.to(device), zb.to(device), wb.to(device)
            opt.zero_grad(set_to_none=True)
            out = gate(xb)
            per_sample = F.binary_cross_entropy_with_logits(
                out, zb, pos_weight=pos_weight, reduction="none"
            )
            loss = (per_sample * wb).mean()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)
        last_loss = total_loss / max(total_n, 1)

    gate.eval()
    stats: Dict[str, object] = {
        "target_mode": target_mode,
        "clean_only": clean_only,
        "use_hidden_features": use_hidden_features,
        "n_train": int(keep.sum().item()),
        "final_loss": round(last_loss, 5),
        "positive_rate": round(pos_rate, 4),
        "tail_positive_count": int(((target > 0.5) & (is_tail > 0.5)).sum().item()),
        "input_dim": int(x_all.shape[-1]),
    }
    return gate, stats
