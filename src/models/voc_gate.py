"""Counterfactual Value-of-Compute (VoC) Routing Gate (Day 6 Proof-of-Concept).

Predicts P(f_L(x) != f_l(x) | h_l(x), p_l(x), H(p_l)) — i.e., whether escalating to
full depth L will actually flip the prediction (up-weighted on tail predictions), rather
than firing blindly on irreducible aleatoric noise where deeper layers also fail.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def build_voc_input_features(
    logits_l: torch.Tensor,
    hidden_l: Optional[torch.Tensor] = None,
    use_hidden_features: bool = True,
) -> torch.Tensor:
    """Assemble lightweight input vector for the VoC gate at exit depth l.

    Includes:
      - Softmax probabilities p_l (or top-k summary + entropy for very large C)
      - Max probability, top1-top2 margin, normalized entropy
      - Optional hidden representation h_l (set use_hidden_features=False for ablation)
    """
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
    """Tiny 2-layer MLP predicting escalation probability q_l in [0, 1]."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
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
    *,
    target_mode: str = "voc_rescue",
    hidden_dim: int = 128,
    dropout: float = 0.1,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    tail_weight: float = 8.0,
    use_hidden_features: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Tuple[VoCGateMLP, Dict[str, float]]:
    """Train a Counterfactual Value-of-Compute (VoC) gate on cached calibration tensors.

    Supported targets:
      - `voc_rescue` (default, matches Eq. in PhD pitch):
          z_l = 1[y_hat_l != y AND y_hat_L == y] on labeled Cal samples (0 on unlabeled aleatoric
          frames where y < 0). Escalates ONLY when depth L genuinely rescues a shallow error,
          explicitly suppressing irreducible aleatoric noise where both shallow & deep fail!
      - `disagreement` (self-supervised ablation, requires zero ground-truth labels):
          z_l = 1[y_hat_l != y_hat_L].
    """
    x_all = build_voc_input_features(
        cal_logits_l, cal_hidden_l, use_hidden_features=use_hidden_features
    )
    pred_l = cal_logits_l.argmax(dim=-1)
    pred_full = cal_logits_full.argmax(dim=-1)

    if target_mode == "voc_rescue" and cal_labels is not None:
        y = cal_labels.long()
        labeled = y >= 0
        # Positive iff shallow exit is wrong AND full depth rescues the true label
        target = (labeled & (pred_l != y) & (pred_full == y)).float()
        tail_ref = y
    elif target_mode == "disagreement":
        target = (pred_l != pred_full).float()
        tail_ref = pred_full
    else:
        raise ValueError(f"Unsupported target_mode={target_mode} (cal_labels provided={cal_labels is not None})")

    # Asymmetric tail weighting: heavily penalize failing to escalate a recoverable tail error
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

    # Positive-class balancing so rare rescues aren't drowned out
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
    stats = {
        "target_mode": target_mode,
        "final_loss": round(last_loss, 5),
        "positive_rate": round(pos_rate, 4),
        "tail_positive_count": int(((target > 0.5) & (is_tail > 0.5)).sum().item()),
        "input_dim": int(x_all.shape[-1]),
    }
    return gate, stats
