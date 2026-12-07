"""Track A: Exponential CIFAR-100-LT (rho=100) + Strictly Held-Out Unseen Corruptions.

Leak-free 5-way partition:
  - `train`:   imbalanced CIFAR-100-LT training subset (500 -> 5 samples/class)
  - `val`:     20% of CIFAR-100 test (clean only) -> checkpoint selection ONLY
  - `cal_fit`: 20% of CIFAR-100 test (clean + optional gaussian_noise probe) -> T_l & VoC fitting ONLY
  - `cal_crc`: 20% of CIFAR-100 test (clean only) -> strictly exchangeable CRC threshold calibration ONLY
  - `test`:    40% of CIFAR-100 test (clean + STRICTLY UNSEEN blur/pixelate/fog corruptions) -> final eval

Yields (image_tensor, label, subgroup_tag, group_id):
  - subgroup_tag 0 = Head   (train count > 100)
  - subgroup_tag 1 = Medium (20 <= train count <= 100)
  - subgroup_tag 2 = Tail   (train count < 20)
  - subgroup_tag 3 = Aleatoric Probe (held-out unseen severity-5 corruptions in Test)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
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


def _apply_synthetic_corruption(img_np: np.ndarray, rng: np.random.Generator, mode: str) -> np.ndarray:
    """Deterministic severity-5 corruptions separated strictly between Cal (`gaussian_noise`)
    and held-out Test (`defocus_blur`, `pixelate`, `low_contrast_fog`).
    """
    pil = Image.fromarray(img_np)
    if mode == "gaussian_noise":
        arr = img_np.astype(np.float32) / 255.0
        noise = rng.normal(loc=0.0, scale=0.22, size=arr.shape).astype(np.float32)
        return (np.clip(arr + noise, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    if mode == "defocus_blur":
        return np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.uint8)
    if mode == "pixelate":
        # Severe down-up pixelation on 32x32 CIFAR images (32 -> 8 -> 32)
        small = pil.resize((8, 8), resample=Image.BILINEAR)
        return np.asarray(small.resize(pil.size, resample=Image.NEAREST), dtype=np.uint8)
    if mode == "low_contrast_fog":
        # Heavy contrast washout + slight blur mimicking fog/glare
        washed = ImageEnhance.Contrast(pil).enhance(0.18)
        washed = washed.filter(ImageFilter.GaussianBlur(radius=1.2))
        return np.asarray(washed, dtype=np.uint8)
    raise ValueError(f"Unknown synthetic corruption mode: {mode}")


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


def _load_or_generate_corruptions(
    clean_images: np.ndarray,
    clean_labels: np.ndarray,
    indices: np.ndarray,
    cifar100_c_dir: Path,
    official_files: List[str],
    synthetic_modes: List[str],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Load official CIFAR-100-C severity-5 arrays if available; else synthesize cleanly."""
    all_official_exist = all((cifar100_c_dir / f).exists() for f in official_files) and (
        cifar100_c_dir / "labels.npy"
    ).exists()

    if all_official_exist:
        chunks = np.array_split(indices, len(official_files))
        img_parts = []
        lbl_parts = []
        for fname, ch in zip(official_files, chunks):
            arr_s5 = np.load(cifar100_c_dir / fname)[40000:50000]
            img_parts.append(arr_s5[ch])
            lbl_parts.append(clean_labels[ch])
        return (
            np.concatenate(img_parts, axis=0),
            np.concatenate(lbl_parts, axis=0),
            "official_cifar100_c:" + "+".join(f.replace(".npy", "") for f in official_files),
        )

    rng = np.random.default_rng(seed)
    chunks = np.array_split(indices, len(synthetic_modes))
    img_parts = []
    lbl_parts = []
    for mode, ch in zip(synthetic_modes, chunks):
        out = np.empty((len(ch), *clean_images.shape[1:]), dtype=np.uint8)
        for i, orig_idx in enumerate(ch):
            out[i] = _apply_synthetic_corruption(clean_images[orig_idx], rng, mode)
        img_parts.append(out)
        lbl_parts.append(clean_labels[ch].copy())
    return (
        np.concatenate(img_parts, axis=0),
        np.concatenate(lbl_parts, axis=0),
        "synthetic_sev5:" + "+".join(synthetic_modes),
    )


def build_cifar100_lt_dataloaders(
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, DataLoader], Dict[str, Any]]:
    """Construct leak-free 5-way DataLoaders (`train`, `val`, `cal_fit`, `cal_crc`, `test`)."""
    ds_cfg = cfg["dataset"]
    seed = int(cfg.get("seed", 42))
    data_root = Path(ds_cfg["data_root"])
    data_root.mkdir(parents=True, exist_ok=True)
    img_size = int(ds_cfg.get("image_size", 224))
    imbalance_ratio = float(ds_cfg.get("imbalance_ratio", 100.0))

    val_frac = float(ds_cfg.get("val_fraction", 0.20))
    cal_fit_frac = float(ds_cfg.get("cal_fit_fraction", 0.20))
    cal_crc_frac = float(ds_cfg.get("cal_crc_fraction", 0.20))
    if val_frac + cal_fit_frac + cal_crc_frac >= 0.90:
        raise ValueError("val_fraction + cal_fit_fraction + cal_crc_fraction must leave >=10% for test.")

    test_probe_count = int(ds_cfg.get("test_aleatoric_probe_count", 1200))
    cal_fit_probe_count = int(ds_cfg.get("cal_fit_aleatoric_probe_count", 400))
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

    # 1. Deterministic exponential long-tailed training set
    rng = np.random.default_rng(seed)
    class_counts = compute_exponential_lt_counts(100, 500, imbalance_ratio)
    cls_to_subgroup = assign_frequency_subgroups(class_counts)

    selected_train_idx: List[int] = []
    for c, target_n in enumerate(class_counts):
        c_idx = np.where(train_lbls_all == c)[0]
        chosen = rng.choice(c_idx, size=target_n, replace=False)
        selected_train_idx.extend(chosen.tolist())

    sel_train = np.asarray(selected_train_idx, dtype=np.int64)
    train_ds = TaggedImageArrayDataset(
        train_imgs_all[sel_train],
        train_lbls_all[sel_train],
        np.asarray([cls_to_subgroup[int(y)] for y in train_lbls_all[sel_train]], dtype=np.int64),
        sel_train,
        train_tf,
    )

    # 2. Stratified 4-way disjoint partition of CIFAR-100 test set (100 samples/class)
    val_idx_l, cal_fit_idx_l, cal_crc_idx_l, test_idx_l = [], [], [], []
    for c in range(100):
        c_idx = np.where(test_lbls_all == c)[0]
        perm = rng.permutation(c_idx)
        n = len(perm)
        n_val = int(round(n * val_frac))
        n_cf = int(round(n * cal_fit_frac))
        n_cc = int(round(n * cal_crc_frac))
        val_idx_l.extend(perm[:n_val].tolist())
        cal_fit_idx_l.extend(perm[n_val : n_val + n_cf].tolist())
        cal_crc_idx_l.extend(perm[n_val + n_cf : n_val + n_cf + n_cc].tolist())
        test_idx_l.extend(perm[n_val + n_cf + n_cc :].tolist())

    val_idx = np.asarray(val_idx_l, dtype=np.int64)
    cal_fit_idx = np.asarray(cal_fit_idx_l, dtype=np.int64)
    cal_crc_idx = np.asarray(cal_crc_idx_l, dtype=np.int64)
    test_idx = np.asarray(test_idx_l, dtype=np.int64)

    # Mandatory pairwise disjointness assertion
    sets = [set(val_idx.tolist()), set(cal_fit_idx.tolist()), set(cal_crc_idx.tolist()), set(test_idx.tolist())]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), f"CRITICAL: Overlap detected between splits {i} and {j}!"

    def make_clean_ds(idx: np.ndarray) -> TaggedImageArrayDataset:
        return TaggedImageArrayDataset(
            test_imgs_all[idx],
            test_lbls_all[idx],
            np.asarray([cls_to_subgroup[int(y)] for y in test_lbls_all[idx]], dtype=np.int64),
            idx,
            eval_tf,
        )

    val_ds = make_clean_ds(val_idx)
    cal_fit_clean_ds = make_clean_ds(cal_fit_idx)
    cal_crc_ds = make_clean_ds(cal_crc_idx)  # 100% clean, never corrupted, preserves exact CRC exchangeability!
    test_clean_ds = make_clean_ds(test_idx)

    # 3. Strictly UNSEEN Test corruptions (Test = blur/pixelate/fog vs Cal_Fit = gaussian_noise ONLY)
    cifar100_c_dir = Path(ds_cfg.get("cifar100_c_dir", "./data_cache/CIFAR-100-C"))

    n_cf_probe = min(cal_fit_probe_count, len(cal_fit_idx))
    if n_cf_probe > 0:
        cf_probe_src = rng.choice(cal_fit_idx, size=n_cf_probe, replace=False)
        cf_p_imgs, cf_p_lbls, cal_probe_source = _load_or_generate_corruptions(
            test_imgs_all,
            test_lbls_all,
            cf_probe_src,
            cifar100_c_dir,
            official_files=["gaussian_noise.npy"],
            synthetic_modes=["gaussian_noise"],
            seed=seed + 701,
        )
        cal_fit_probe_ds = TaggedImageArrayDataset(
            cf_p_imgs,
            cf_p_lbls,
            np.full(len(cf_p_lbls), 3, dtype=np.int64),
            cf_probe_src + 100_000,
            eval_tf,
        )
        cal_fit_ds: Dataset = ConcatDataset([cal_fit_clean_ds, cal_fit_probe_ds])
    else:
        cal_probe_source = "none"
        cal_fit_ds = cal_fit_clean_ds

    n_te_probe = min(test_probe_count, len(test_idx))
    te_probe_src = rng.choice(test_idx, size=n_te_probe, replace=False)
    te_p_imgs, te_p_lbls, test_probe_source = _load_or_generate_corruptions(
        test_imgs_all,
        test_lbls_all,
        te_probe_src,
        cifar100_c_dir,
        official_files=["defocus_blur.npy", "frost.npy", "motion_blur.npy"],
        synthetic_modes=["defocus_blur", "pixelate", "low_contrast_fog"],
        seed=seed + 909,
    )
    test_probe_ds = TaggedImageArrayDataset(
        te_p_imgs,
        te_p_lbls,
        np.full(len(te_p_lbls), 3, dtype=np.int64),
        te_probe_src + 200_000,
        eval_tf,
    )
    test_ds: Dataset = ConcatDataset([test_clean_ds, test_probe_ds])

    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "cal_fit": DataLoader(cal_fit_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "cal_crc": DataLoader(cal_crc_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
    }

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
        "cal_aleatoric_probe_source": cal_probe_source,
        "test_aleatoric_probe_source": test_probe_source,
        "sizes": {k: len(v.dataset) for k, v in loaders.items()},
    }
    return loaders, meta
