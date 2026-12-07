"""Dataset builders for Track A (CIFAR-100-LT + Unseen Corruptions) and Track B (Kvasir-Capsule).

All builders return `(loaders_dict, dataset_meta)` with 5 strictly disjoint splits:
  - `train`:   model/exit training
  - `val`:     checkpoint selection ONLY (never touches calibration or test)
  - `cal_fit`: temperature scaling T_l and VoC gate training ONLY
  - `cal_crc`: strictly untouched split-conformal calibration set (preserves exchangeability)
  - `test`:    untouched final evaluation (with strictly unseen corruptions on Track A)
"""

from .cifar_lt import build_cifar100_lt_dataloaders
from .kvasir_capsule import build_kvasir_capsule_dataloaders

SUBGROUP_HEAD = 0
SUBGROUP_MEDIUM = 1
SUBGROUP_TAIL = 2
SUBGROUP_ALEATORIC = 3

SUBGROUP_NAMES = {
    SUBGROUP_HEAD: "head",
    SUBGROUP_MEDIUM: "medium",
    SUBGROUP_TAIL: "tail",
    SUBGROUP_ALEATORIC: "aleatoric_probe",
}


def build_dataloaders(cfg: dict):
    """Unified factory returning (loaders_dict, dataset_meta)."""
    name = cfg["dataset"]["name"].lower()
    if name == "cifar100_lt":
        return build_cifar100_lt_dataloaders(cfg)
    if name == "kvasir_capsule":
        return build_kvasir_capsule_dataloaders(cfg)
    raise ValueError(f"Unsupported dataset: {name}")
