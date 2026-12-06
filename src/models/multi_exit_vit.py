"""Multi-Exit Vision Transformer (timm ViT-Small / ViT-Tiny) and Logit-Adjusted Loss."""

from __future__ import annotations

from typing import Dict, List, Sequence

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedCrossEntropy(nn.Module):
    """Post-hoc-free Logit Adjustment during training (Menon et al., ICLR 2021).

    Adds `tau * log(pi)` to training logits so the learned model naturally predicts
    class-balanced posteriors at inference time without collapsing tail recall.
    """

    def __init__(self, class_counts: Sequence[int], tau: float = 1.0) -> None:
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
        priors = counts / counts.sum()
        self.register_buffer("log_prior", torch.log(priors))
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted = logits + self.tau * self.log_prior.to(logits.device, dtype=logits.dtype)
        return F.cross_entropy(adjusted, targets)


class MultiExitViT(nn.Module):
    """Wraps a timm ViT with lightweight exit heads at specified 1-indexed Transformer blocks.

    Example: for `vit_small_patch16_224` (12 blocks), `exit_depths=[3, 6, 9, 12]` yields
    relative compute costs [0.25, 0.50, 0.75, 1.00] while preserving exact pretrained
    final-layer normalization and head semantics at block 12.
    """

    def __init__(
        self,
        backbone_name: str = "vit_small_patch16_224",
        num_classes: int = 100,
        exit_depths: Sequence[int] = (3, 6, 9, 12),
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=num_classes
        )
        self.total_blocks = len(self.backbone.blocks)
        self.exit_depths = sorted({int(d) for d in exit_depths})
        if self.exit_depths[-1] != self.total_blocks:
            raise ValueError(
                f"Final exit depth must equal total blocks ({self.total_blocks}); got {self.exit_depths}"
            )
        if self.exit_depths[0] < 1:
            raise ValueError(f"Exit depths must be 1-indexed; got {self.exit_depths}")

        self.embed_dim = int(self.backbone.embed_dim)
        self.num_classes = num_classes

        # Intermediate exit heads (final exit uses backbone.norm + backbone.head)
        self.intermediate_heads = nn.ModuleDict()
        for d in self.exit_depths[:-1]:
            self.intermediate_heads[str(d)] = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Dropout(dropout),
                nn.Linear(self.embed_dim, num_classes),
            )

    @property
    def relative_compute(self) -> Dict[int, float]:
        """Normalized FLOP fraction per exit depth (head overhead <0.3%)."""
        return {d: float(d) / float(self.total_blocks) for d in self.exit_depths}

    def freeze_trunk(self) -> None:
        """Freeze backbone parameters for Regime A (post-hoc intermediate exit training)."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.intermediate_heads.parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters for full-trunk or Regime B joint training."""
        for p in self.parameters():
            p.requires_grad = True

    def _pool_token(self, x: torch.Tensor) -> torch.Tensor:
        """Extract [CLS] token (or global average if backbone has no class token)."""
        if getattr(self.backbone, "num_prefix_tokens", 1) > 0:
            return x[:, 0]
        return x.mean(dim=1)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        if hasattr(self.backbone, "patch_drop"):
            x = self.backbone.patch_drop(x)
        if hasattr(self.backbone, "norm_pre"):
            x = self.backbone.norm_pre(x)

        logits_by_depth: Dict[int, torch.Tensor] = {}
        feats_by_depth: Dict[int, torch.Tensor] = {}

        exit_set = set(self.exit_depths)
        final_depth = self.exit_depths[-1]

        for idx, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            depth = idx + 1
            if depth in exit_set:
                if depth == final_depth:
                    x_final = self.backbone.norm(x)
                    if hasattr(self.backbone, "forward_head"):
                        feat = self.backbone.forward_head(x_final, pre_logits=True)
                        logit = self.backbone.head(feat)
                    else:
                        feat = self._pool_token(x_final)
                        logit = self.backbone.head(feat)
                else:
                    feat = self._pool_token(x)
                    head = self.intermediate_heads[str(depth)]
                    # Apply LayerNorm before returning cached hidden features for VoC gate stability
                    feat_normed = head[0](feat)
                    logit = head[2](head[1](feat_normed))
                    feat = feat_normed

                logits_by_depth[depth] = logit
                if return_features:
                    feats_by_depth[depth] = feat

        out: Dict[str, Dict[int, torch.Tensor]] = {"logits": logits_by_depth}
        if return_features:
            out["features"] = feats_by_depth
        return out
