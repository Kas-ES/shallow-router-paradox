"""Dataset builders for Track A (CIFAR-100-LT + C) and Track B (Kvasir-Capsule)."""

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
    """Unified factory returning (train_loader, cal_loader, test_loader, dataset_meta)."""
    name = cfg["dataset"]["name"].lower()
    if name == "cifar100_lt":
        return build_cifar100_lt_dataloaders(cfg)
    if name == "kvasir_capsule":
        return build_kvasir_capsule_dataloaders(cfg)
    raise ValueError(f"Unsupported dataset: {name}")
