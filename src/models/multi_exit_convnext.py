"""Multi-Exit ConvNeXt (cross-family architectural sanity check for Day 5)."""

from __future__ import annotations

from typing import Dict, Sequence

import timm
import torch
import torch.nn as nn


class MultiExitConvNeXt(nn.Module):
    """Wraps a timm ConvNeXt with exit heads after hierarchical stages {1, 2, 3, 4}."""

    # Approximate cumulative relative FLOP fractions for ConvNeXt-Tiny stages [3, 3, 9, 3]
    STAGE_REL_FLOPS = {1: 0.19, 2: 0.37, 3: 0.85, 4: 1.00}

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        num_classes: int = 100,
        exit_depths: Sequence[int] = (1, 2, 3, 4),
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=num_classes
        )
        self.total_stages = len(self.backbone.stages)
        self.exit_depths = sorted({int(d) for d in exit_depths})
        if self.exit_depths[-1] != self.total_stages:
            raise ValueError(
                f"Final exit depth must equal total stages ({self.total_stages}); got {self.exit_depths}"
            )

        self.num_classes = num_classes
        self.intermediate_heads = nn.ModuleDict()

        # Infer exact channel width per ConvNeXt stage via feature_info
        stage_dims = [int(info["num_chs"]) for info in self.backbone.feature_info]
        self.stage_dims = stage_dims

        for d in self.exit_depths[:-1]:
            dim = stage_dims[d - 1]
            self.intermediate_heads[str(d)] = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Dropout(dropout),
                nn.Linear(dim, num_classes),
            )

    @property
    def relative_compute(self) -> Dict[int, float]:
        return {d: self.STAGE_REL_FLOPS.get(d, float(d) / float(self.total_stages)) for d in self.exit_depths}

    def freeze_trunk(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.intermediate_heads.parameters():
            p.requires_grad = True

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Dict[str, Dict[int, torch.Tensor]]:
        x = self.backbone.stem(x)
        logits_by_depth: Dict[int, torch.Tensor] = {}
        feats_by_depth: Dict[int, torch.Tensor] = {}

        exit_set = set(self.exit_depths)
        final_depth = self.exit_depths[-1]

        for idx, stage in enumerate(self.backbone.stages):
            x = stage(x)
            depth = idx + 1
            if depth in exit_set:
                if depth == final_depth:
                    feat = self.backbone.forward_head(x, pre_logits=True)
                    logit = self.backbone.head.fc(feat) if hasattr(self.backbone.head, "fc") else self.backbone.head(feat)
                else:
                    pooled = x.mean(dim=(-2, -1))
                    head = self.intermediate_heads[str(depth)]
                    feat = head[0](pooled)
                    logit = head[2](head[1](feat))

                logits_by_depth[depth] = logit
                if return_features:
                    feats_by_depth[depth] = feat

        out: Dict[str, Dict[int, torch.Tensor]] = {"logits": logits_by_depth}
        if return_features:
            out["features"] = feats_by_depth
        return out
