"""Track B: Video-disjoint 5-way Kvasir-Capsule loader with explicit Reduced-Mucosal-View probe.

Strict hygiene guarantees:
  1. Never splits at the frame level; asserts zero video_id overlap across all 5 splits:
     `train`, `val` (checkpoint selection), `cal_fit` (T_l & VoC), `cal_crc` (exchangeable CRC), `test`.
  2. Tags `Reduced Mucosal View` (case/punctuation normalized) explicitly as subgroup_tag=3 (label=-1).
  3. Reports exact video-cluster counts and finite-sample cluster conformal resolution 1/(M_cal_crc + 1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _norm_class(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())


def _is_aleatoric(name: str) -> bool:
    norm = _norm_class(name)
    return ("reduced" in norm and "view" in norm) or norm == "reduced mucosal view"


_NON_PATHOLOGY_NORM = {
    "normal clean mucosa",
    "pylorus",
    "ileocecal valve",
    "ileo cecal valve",
    "ampulla of vater",
}


def _is_non_pathology(name: str) -> bool:
    return _norm_class(name) in _NON_PATHOLOGY_NORM


def _read_kvasir_metadata(csv_path: Path) -> pd.DataFrame:
    """Read official Kvasir-Capsule metadata.csv (handles both ';' and ',' delimiters)."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Kvasir-Capsule metadata.csv not found at {csv_path}. "
            "Download the labelled Kvasir-Capsule release from https://osf.io/dv2ag/ "
            "and pass --data-root / --metadata-csv."
        )
    df = pd.read_csv(csv_path, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]

    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl in {"filename", "file_name", "image"}:
            col_map[c] = "filename"
        elif cl in {"video_id", "video"}:
            col_map[c] = "video_id"
        elif cl in {"finding_class", "class", "label", "finding"}:
            col_map[c] = "finding_class"
    df = df.rename(columns=col_map)

    required = {"filename", "video_id", "finding_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv missing expected columns {missing}; found {list(df.columns)}")
    return df


def _build_image_index(data_root: Path) -> Dict[str, Path]:
    """Recursively index all image files under data_root by basename."""
    exts = {".jpg", ".jpeg", ".png"}
    index: Dict[str, Path] = {}
    if data_root.exists():
        for p in data_root.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                index[p.name] = p
    return index


def _resolve_image_path(
    data_root: Path, filename: str, finding_class: str, image_index: Dict[str, Path] | None = None
) -> Path:
    if image_index is not None and filename in image_index:
        return image_index[filename]
    candidates = [
        data_root / "labelled_images" / "images" / filename,
        data_root / "labelled_images" / finding_class / filename,
        data_root / "images" / filename,
        data_root / finding_class / filename,
        data_root / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def split_videos_5way_stratified(
    df: pd.DataFrame,
    fractions: Dict[str, float],
    seed: int,
) -> Dict[str, List[str]]:
    """Greedy video-level 5-way split balancing pathology-bearing videos across all 5 splits."""
    rng = np.random.default_rng(seed)
    split_names = ["train", "val", "cal_fit", "cal_crc", "test"]
    total_f = sum(fractions[k] for k in split_names)
    targets = {k: fractions[k] / total_f for k in split_names}

    video_stats = []
    for vid, grp in df.groupby("video_id"):
        classes = set(grp["finding_class"].unique())
        has_pathology = any((not _is_non_pathology(c) and not _is_aleatoric(c)) for c in classes)
        n_path = int(
            grp["finding_class"].apply(lambda c: (not _is_non_pathology(c)) and (not _is_aleatoric(c))).sum()
        )
        video_stats.append((str(vid), has_pathology, n_path, len(grp)))

    path_vids = [v for v in video_stats if v[1]]
    norm_vids = [v for v in video_stats if not v[1]]

    path_vids.sort(key=lambda x: (x[2], rng.random()), reverse=True)
    rng.shuffle(norm_vids)

    splits: Dict[str, List[str]] = {k: [] for k in split_names}
    split_path_counts: Dict[str, int] = {k: 0 for k in split_names}
    total_path = sum(v[2] for v in path_vids) or 1

    # Ensure every split gets at least one pathology video when enough pathology videos exist
    for vid, _, n_path, _ in path_vids:
        empty_splits = [k for k in split_names if len(splits[k]) == 0]
        if empty_splits:
            chosen = max(empty_splits, key=lambda k: targets[k])
        else:
            deficits = {k: targets[k] - (split_path_counts[k] / total_path) for k in split_names}
            chosen = max(deficits, key=deficits.get)
        splits[chosen].append(vid)
        split_path_counts[chosen] += n_path

    # Distribute remaining purely normal videos proportionally
    n_norm = len(norm_vids)
    cursor = 0
    for i, k in enumerate(split_names):
        if i == len(split_names) - 1:
            take = n_norm - cursor
        else:
            take = int(round(n_norm * targets[k]))
            take = min(take, n_norm - cursor)
        splits[k].extend([v[0] for v in norm_vids[cursor : cursor + take]])
        cursor += take

    # Mandatory pairwise video-disjoint assertion
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            si, sj = set(splits[split_names[i]]), set(splits[split_names[j]])
            assert si.isdisjoint(sj), (
                f"CRITICAL: Video-level leakage between {split_names[i]} and {split_names[j]}!"
            )
    return splits


class KvasirCapsuleDataset(Dataset):
    """Frame dataset returning (image_tensor, label, subgroup_tag, video_numeric_id)."""

    def __init__(
        self,
        records: List[Tuple[Path, int, int, int]],
        transform: transforms.Compose,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, int]:
        path, label, subgroup, vid_num = self.records[idx]
        with Image.open(path) as img:
            x = self.transform(img.convert("RGB"))
        return x, label, subgroup, vid_num


def build_kvasir_capsule_dataloaders(
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, DataLoader], Dict[str, Any]]:
    """Build strictly video-disjoint 5-way DataLoaders (`train`, `val`, `cal_fit`, `cal_crc`, `test`)."""
    ds_cfg = cfg["dataset"]
    seed = int(cfg.get("seed", 42))
    data_root = Path(ds_cfg["data_root"])
    csv_path = Path(ds_cfg["metadata_csv"])
    task_mode = ds_cfg.get("task_mode", "binary_triage")
    img_size = int(ds_cfg.get("image_size", 224))
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(ds_cfg.get("num_workers", 4))

    df = _read_kvasir_metadata(csv_path)
    df["video_id"] = df["video_id"].astype(str)
    print("[Kvasir-Capsule] metadata.csv finding_class counts:")
    for cls_name, cnt in df["finding_class"].value_counts().items():
        tag = "ALEATORIC" if _is_aleatoric(cls_name) else ("NON-PATH" if _is_non_pathology(cls_name) else "PATHOLOGY")
        v_cnt = int(df[df["finding_class"] == cls_name]["video_id"].nunique())
        print(f"  {cls_name:<28s}: {cnt:6d} frames across {v_cnt:2d} videos  [{tag}]")

    fracs = {
        "train": float(ds_cfg.get("train_video_fraction", 0.50)),
        "val": float(ds_cfg.get("val_video_fraction", 0.14)),
        "cal_fit": float(ds_cfg.get("cal_fit_video_fraction", 0.12)),
        "cal_crc": float(ds_cfg.get("cal_crc_video_fraction", 0.12)),
        "test": float(ds_cfg.get("test_video_fraction", 0.12)),
    }
    vid_splits = split_videos_5way_stratified(df, fracs, seed=seed)
    all_vids = sorted(df["video_id"].unique().tolist())
    vid_to_int = {v: i for i, v in enumerate(all_vids)}

    if task_mode == "binary_triage":
        num_classes = 2
        tail_classes = [1]
        head_classes = [0]
        medium_classes: List[int] = []

        def map_row(finding: str, include_aleatoric: bool):
            if _is_aleatoric(finding):
                return (-1, 3) if include_aleatoric else None
            if _is_non_pathology(finding):
                return (0, 0)
            return (1, 2)

    elif task_mode == "multiclass":
        non_aleatoric = df[~df["finding_class"].apply(_is_aleatoric)]
        tr_classes = set(non_aleatoric[non_aleatoric["video_id"].isin(vid_splits["train"])]["finding_class"])
        te_classes = set(non_aleatoric[non_aleatoric["video_id"].isin(vid_splits["test"])]["finding_class"])
        valid_classes = sorted(tr_classes & te_classes)
        cls_to_id = {c: i for i, c in enumerate(valid_classes)}
        num_classes = len(valid_classes)

        tr_counts_series = (
            non_aleatoric[non_aleatoric["video_id"].isin(vid_splits["train"])]["finding_class"].value_counts()
        )
        total_tr = max(int(tr_counts_series.sum()), 1)
        head_classes = [cls_to_id[c] for c in valid_classes if tr_counts_series.get(c, 0) / total_tr >= 0.15]
        medium_classes = [
            cls_to_id[c] for c in valid_classes if 0.03 <= tr_counts_series.get(c, 0) / total_tr < 0.15
        ]
        tail_classes = [cls_to_id[c] for c in valid_classes if tr_counts_series.get(c, 0) / total_tr < 0.03]

        def map_row(finding: str, include_aleatoric: bool):
            if _is_aleatoric(finding):
                return (-1, 3) if include_aleatoric else None
            if finding not in cls_to_id:
                return None
            cid = cls_to_id[finding]
            sg = 0 if cid in head_classes else (1 if cid in medium_classes else 2)
            return (cid, sg)
    else:
        raise ValueError(f"Unknown task_mode: {task_mode}")

    image_index = _build_image_index(data_root)
    print(f"[Kvasir-Capsule] Indexed {len(image_index)} extracted images under {data_root}")

    def build_records(vid_list: List[str], include_aleatoric: bool) -> List[Tuple[Path, int, int, int]]:
        sub = df[df["video_id"].isin(vid_list)]
        recs: List[Tuple[Path, int, int, int]] = []
        missing: List[str] = []
        for row in sub.itertuples(index=False):
            mapped = map_row(str(row.finding_class), include_aleatoric=include_aleatoric)
            if mapped is None:
                continue
            label, subgroup = mapped
            fname = str(row.filename)
            img_path = _resolve_image_path(data_root, fname, str(row.finding_class), image_index)
            if not img_path.exists():
                missing.append(fname)
                continue
            recs.append((img_path, label, subgroup, vid_to_int[str(row.video_id)]))
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images listed in metadata.csv were not found under {data_root} "
                f"(first 5: {missing[:5]}). Make sure all Kvasir-Capsule .tar.gz archives are extracted!"
            )
        return recs

    train_recs = build_records(vid_splits["train"], include_aleatoric=False)
    val_recs = build_records(vid_splits["val"], include_aleatoric=False)
    cal_fit_recs = build_records(vid_splits["cal_fit"], include_aleatoric=True)
    cal_crc_recs = build_records(vid_splits["cal_crc"], include_aleatoric=False)  # Clean CRC only!
    test_recs = build_records(vid_splits["test"], include_aleatoric=True)

    class_counts = [0] * num_classes
    for _, lbl, _, _ in train_recs:
        class_counts[lbl] += 1

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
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

    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(
            KvasirCapsuleDataset(train_recs, train_tf),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "val": DataLoader(
            KvasirCapsuleDataset(val_recs, eval_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "cal_fit": DataLoader(
            KvasirCapsuleDataset(cal_fit_recs, eval_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "cal_crc": DataLoader(
            KvasirCapsuleDataset(cal_crc_recs, eval_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "test": DataLoader(
            KvasirCapsuleDataset(test_recs, eval_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
    }

    m_crc = len(vid_splits["cal_crc"])
    meta: Dict[str, Any] = {
        "dataset_name": "kvasir_capsule",
        "task_mode": task_mode,
        "num_classes": num_classes,
        "class_counts": class_counts,
        "head_classes": head_classes,
        "medium_classes": medium_classes,
        "tail_classes": tail_classes,
        "videos": {k: len(v) for k, v in vid_splits.items()},
        "cluster_crc_resolution_floor": round(1.0 / (m_crc + 1.0), 4),
        "sizes": {k: len(v.dataset) for k, v in loaders.items()},
    }
    print(
        f"[Kvasir-Capsule] Video counts: {meta['videos']} | "
        f"Cluster-level conformal resolution floor 1/(M_crc+1) = {meta['cluster_crc_resolution_floor']:.3f}"
    )
    return loaders, meta
