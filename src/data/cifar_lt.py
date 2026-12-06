"""Track A: Exponential CIFAR-100-LT (rho=100) + CIFAR-100-C / synthetic aleatoric probe.

Yields (image_tensor, label, subgroup_tag, group_id) tuples matching Track B's interface:
  - subgroup_tag 0 = Head   (train count > 100)
  - subgroup_tag 1 = Medium (20 <= train count <= 100)
  - subgroup_tag 2 = Tail   (train count < 20)
  - subgroup_tag 3 = Aleatoric Probe (severity-5 blur/noise corruption)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def compute_exponential_lt_counts(
    num_classes: int = 100, max_count: int = 500, imbalance_ratio: float = 100.0
) -> List[int]:
    """Standard exponential long-tail class counts (Cui et al., CVPR 2019)."""
    counts: List[int] = []
    for cls_idx in range(num_classes):
        num = int(max_count * ((1.0 / imbalance_ratio) ** (cls_idx / max(num_classes - 1, 1))))
        counts.append(max(num, 1))
    return counts


def assign_frequency_subgroups(class_counts: List[int]) -> Dict[int, int]:
    """Map each class index to Head (0), Medium (1), or Tail (2)."""
    mapping: Dict[int, int] = {}
    for c, cnt in enumerate(class_counts):
        if cnt > 100:
            mapping[c] = 0
        elif cnt >= 20:
            mapping[c] = 1
        else:
            mapping[c] = 2
    return mapping


def _apply_synthetic_severity5(img_np: np.ndarray, rng: np.random.Generator, mode: str) -> np.ndarray:
    """Deterministic severity-5 aleatoric degradation when official CIFAR-100-C isn't downloaded."""
    if mode == "defocus_blur":
        pil = Image.fromarray(img_np)
        pil = pil.filter(ImageFilter.GaussianBlur(radius=2.2))
        return np.asarray(pil, dtype=np.uint8)
    # Strong Gaussian noise (severity 5 on 32x32 CIFAR scale)
    arr = img_np.astype(np.float32) / 255.0
    noise = rng.normal(loc=0.0, scale=0.22, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)


class TaggedImageArrayDataset(Dataset):
    """Wraps uint8 HxWx3 numpy images + integer labels + subgroup tags."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        subgroups: np.ndarray,
        group_ids: np.ndarray,
        transform: transforms.Compose,
    ) -> None:
        self.images = images
        self.labels = labels.astype(np.int64)
        self.subgroups = subgroups.astype(np.int64)
        self.group_ids = group_ids.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, int]:
        img = Image.fromarray(self.images[idx])
        x = self.transform(img)
        return x, int(self.labels[idx]), int(self.subgroups[idx]), int(self.group_ids[idx])


def _load_or_generate_aleatoric_probe(
    clean_images: np.ndarray,
    clean_labels: np.ndarray,
    indices: np.ndarray,
    cifar100_c_dir: Path,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Load official CIFAR-100-C severity-5 arrays if available; else synthesize deterministically."""
    blur_path = cifar100_c_dir / "defocus_blur.npy"
    noise_path = cifar100_c_dir / "gaussian_noise.npy"
    labels_path = cifar100_c_dir / "labels.npy"

    if blur_path.exists() and noise_path.exists() and labels_path.exists():
        # Official CIFAR-100-C stores 5 severities stacked (50,000 images); severity 5 is [40000:50000]
        blur_s5 = np.load(blur_path)[40000:50000]
        noise_s5 = np.load(noise_path)[40000:50000]
        half = len(indices) // 2
        idx_blur = indices[:half]
        idx_noise = indices[half:]
        imgs = np.concatenate([blur_s5[idx_blur], noise_s5[idx_noise]], axis=0)
        lbls = np.concatenate([clean_labels[idx_blur], clean_labels[idx_noise]], axis=0)
        return imgs, lbls, "official_cifar100_c_sev5"

    rng = np.random.default_rng(seed + 777)
    half = len(indices) // 2
    out_imgs = np.empty((len(indices), *clean_images.shape[1:]), dtype=np.uint8)
    for i, orig_idx in enumerate(indices):
        mode = "defocus_blur" if i < half else "gaussian_noise"
        out_imgs[i] = _apply_synthetic_severity5(clean_images[orig_idx], rng, mode)
    out_lbls = clean_labels[indices].copy()
    return out_imgs, out_lbls, "synthetic_sev5_blur_and_noise"


def build_cifar100_lt_dataloaders(
    cfg: Dict[str, Any],
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Construct Train (LT), Cal (clean + aleatoric), and Test (clean + aleatoric) DataLoaders."""
    ds_cfg = cfg["dataset"]
    seed = int(cfg.get("seed", 42))
    data_root = Path(ds_cfg["data_root"])
    data_root.mkdir(parents=True, exist_ok=True)
    img_size = int(ds_cfg.get("image_size", 224))
    imbalance_ratio = float(ds_cfg.get("imbalance_ratio", 100.0))
    cal_fraction = float(ds_cfg.get("cal_fraction", 0.40))
    probe_total = int(ds_cfg.get("aleatoric_probe_count", 2000))
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 4))

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(img_size, padding=16),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    raw_train = datasets.CIFAR100(root=str(data_root), train=True, download=True)
    raw_test = datasets.CIFAR100(root=str(data_root), train=False, download=True)

    train_imgs_all = np.asarray(raw_train.data)
    train_lbls_all = np.asarray(raw_train.targets, dtype=np.int64)
    test_imgs_all = np.asarray(raw_test.data)
    test_lbls_all = np.asarray(raw_test.targets, dtype=np.int64)

    # 1. Build deterministic exponential long-tailed training set
    rng = np.random.default_rng(seed)
    class_counts = compute_exponential_lt_counts(100, 500, imbalance_ratio)
    cls_to_subgroup = assign_frequency_subgroups(class_counts)

    selected_train_idx: List[int] = []
    for c, target_n in enumerate(class_counts):
        c_idx = np.where(train_lbls_all == c)[0]
        chosen = rng.choice(c_idx, size=target_n, replace=False)
        selected_train_idx.extend(chosen.tolist())

    selected_train_idx_arr = np.asarray(selected_train_idx, dtype=np.int64)
    train_imgs = train_imgs_all[selected_train_idx_arr]
    train_lbls = train_lbls_all[selected_train_idx_arr]
    train_subgroups = np.asarray([cls_to_subgroup[int(y)] for y in train_lbls], dtype=np.int64)
    train_ds = TaggedImageArrayDataset(
        train_imgs, train_lbls, train_subgroups, selected_train_idx_arr, train_tf
    )

    # 2. Stratified, strictly disjoint Cal vs Test partition of CIFAR-100 test set (100 samples/class)
    cal_idx_list: List[int] = []
    test_idx_list: List[int] = []
    for c in range(100):
        c_idx = np.where(test_lbls_all == c)[0]
        perm = rng.permutation(c_idx)
        n_cal = int(round(len(perm) * cal_fraction))
        cal_idx_list.extend(perm[:n_cal].tolist())
        test_idx_list.extend(perm[n_cal:].tolist())

    cal_idx = np.asarray(cal_idx_list, dtype=np.int64)
    test_idx = np.asarray(test_idx_list, dtype=np.int64)
    assert set(cal_idx.tolist()).isdisjoint(set(test_idx.tolist())), "Cal/Test leakage detected!"

    cal_clean_ds = TaggedImageArrayDataset(
        test_imgs_all[cal_idx],
        test_lbls_all[cal_idx],
        np.asarray([cls_to_subgroup[int(y)] for y in test_lbls_all[cal_idx]], dtype=np.int64),
        cal_idx,
        eval_tf,
    )
    test_clean_ds = TaggedImageArrayDataset(
        test_imgs_all[test_idx],
        test_lbls_all[test_idx],
        np.asarray([cls_to_subgroup[int(y)] for y in test_lbls_all[test_idx]], dtype=np.int64),
        test_idx,
        eval_tf,
    )

    # 3. Inject strictly disjoint Aleatoric Probes (derived only from each split's own indices)
    cifar100_c_dir = Path(ds_cfg.get("cifar100_c_dir", "./data_cache/CIFAR-100-C"))
    n_cal_probe = min(int(round(probe_total * cal_fraction)), len(cal_idx))
    n_test_probe = min(probe_total - n_cal_probe, len(test_idx))

    cal_probe_src = rng.choice(cal_idx, size=n_cal_probe, replace=False)
    test_probe_src = rng.choice(test_idx, size=n_test_probe, replace=False)

    cal_p_imgs, cal_p_lbls, probe_source = _load_or_generate_aleatoric_probe(
        test_imgs_all, test_lbls_all, cal_probe_src, cifar100_c_dir, seed
    )
    test_p_imgs, test_p_lbls, _ = _load_or_generate_aleatoric_probe(
        test_imgs_all, test_lbls_all, test_probe_src, cifar100_c_dir, seed + 1
    )

    cal_probe_ds = TaggedImageArrayDataset(
        cal_p_imgs,
        cal_p_lbls,
        np.full(len(cal_p_lbls), 3, dtype=np.int64),
        cal_probe_src + 100_000,
        eval_tf,
    )
    test_probe_ds = TaggedImageArrayDataset(
        test_p_imgs,
        test_p_lbls,
        np.full(len(test_p_lbls), 3, dtype=np.int64),
        test_probe_src + 200_000,
        eval_tf,
    )

    cal_ds = ConcatDataset([cal_clean_ds, cal_probe_ds])
    test_ds = ConcatDataset([test_clean_ds, test_probe_ds])

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, drop_last=False
    )
    cal_loader = DataLoader(
        cal_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )

    tail_classes = [c for c, sg in cls_to_subgroup.items() if sg == 2]
    head_classes = [c for c, sg in cls_to_subgroup.items() if sg == 0]
    medium_classes = [c for c, sg in cls_to_subgroup.items() if sg == 1]

    meta: Dict[str, Any] = {
        "dataset_name": "cifar100_lt",
        "num_classes": 100,
        "class_counts": class_counts,
        "head_classes": head_classes,
        "medium_classes": medium_classes,
        "tail_classes": tail_classes,
        "aleatoric_probe_source": probe_source,
        "sizes": {"train": len(train_ds), "cal": len(cal_ds), "test": len(test_ds)},
    }
    return train_loader, cal_loader, test_loader, meta
