"""Multi-exit backbone builders and Counterfactual Value-of-Compute (VoC) gate."""

from typing import Any, Dict

from .multi_exit_convnext import MultiExitConvNeXt
from .multi_exit_vit import LogitAdjustedCrossEntropy, MultiExitViT
from .voc_gate import VoCGateMLP

__all__ = [
    "LogitAdjustedCrossEntropy",
    "MultiExitViT",
    "MultiExitConvNeXt",
    "VoCGateMLP",
    "build_model",
]


def build_model(cfg: Dict[str, Any], num_classes: int):
    """Instantiate MultiExitViT or MultiExitConvNeXt from config."""
    m_cfg = cfg["model"]
    backbone = m_cfg["backbone"]
    pretrained = bool(m_cfg.get("pretrained", True))
    exit_depths = [int(d) for d in m_cfg["exit_depths"]]
    dropout = float(m_cfg.get("dropout", 0.0))

    if backbone.startswith("vit_"):
        return MultiExitViT(
            backbone_name=backbone,
            num_classes=num_classes,
            exit_depths=exit_depths,
            pretrained=pretrained,
            dropout=dropout,
        )
    if backbone.startswith("convnext_"):
        return MultiExitConvNeXt(
            backbone_name=backbone,
            num_classes=num_classes,
            exit_depths=exit_depths,
            pretrained=pretrained,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported backbone family: {backbone}")
