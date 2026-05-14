"""
Stage 2 Fine — Nodule Crop Dataset
====================================
Loads CT + nodule mask from lidc_idri / nlst_labeled.
Crops CT to the precomputed Stage 1 lung bounding box, then hands the crop
to the transform pipeline (which resizes to 256³).

NPZ format expected:
    ct  : data (1,H,W,D) float32   — CT volume normalised [0,1]
    seg : data (1,H,W,D) float32   — binary nodule mask {0,1}

Returns dict:
    image    : (1, *target_size) float32
    label    : (1, *target_size) float32   — binary nodule mask
    filename : str   "<dataset>/<file>.npz"
"""

import json
import os

import numpy as np
from torch.utils.data import Dataset


def get_file_list(ct_dir: str):
    return sorted(f for f in os.listdir(ct_dir) if f.endswith(".npz"))


def get_random_split(filenames, val_ratio=0.15, seed=42):
    rng   = np.random.default_rng(seed)
    files = list(filenames)
    rng.shuffle(files)
    n_val = max(1, int(len(files) * val_ratio))
    return files[n_val:], files[:n_val]


class NoduleFineCropDataset(Dataset):
    """
    Parameters
    ----------
    dataset_configs : list of dicts  {"name": str, "ct_dir": str, "seg_dir": str}
    bbox_json_path  : str  path to JSON produced by scripts/precompute_bboxes.py
    transform       : callable  applied to {"image", "label"} dict
    filenames       : set/list of "<name>/<file>.npz" keys to include;
                      if None, all files with a valid bbox are used
    """

    def __init__(self, dataset_configs, bbox_json_path, transform=None, filenames=None,
                 allow_missing_bbox: bool = False):
        with open(bbox_json_path) as f:
            self.bboxes = json.load(f)

        filter_set = set(filenames) if filenames is not None else None
        self.allow_missing_bbox = allow_missing_bbox

        self.samples  = []
        self.transform = transform

        for ds in dataset_configs:
            name        = ds["name"]
            ct_dir      = ds["ct_dir"]
            seg_dir     = ds["seg_dir"]
            seg_channel = int(ds.get("seg_channel", 0))   # which channel is the nodule mask
            for fname in get_file_list(ct_dir):
                key = f"{name}/{fname}"
                if key not in self.bboxes and not allow_missing_bbox:
                    continue
                if filter_set is not None and key not in filter_set:
                    continue
                self.samples.append({
                    "ct_path":     os.path.join(ct_dir,  fname),
                    "seg_path":    os.path.join(seg_dir, fname),
                    "key":         key,
                    "seg_channel": seg_channel,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]

        ct  = np.load(s["ct_path"])["data"].astype(np.float32)[:1]   # (1,H,W,D)
        seg_full = np.load(s["seg_path"])["data"].astype(np.float32)
        ch = s["seg_channel"]
        if seg_full.ndim == 4 and seg_full.shape[0] > ch:
            seg = seg_full[ch:ch+1]                                  # (1,H,W,D)
        else:
            seg = seg_full[:1]

        if s["key"] in self.bboxes:
            h0, h1, w0, w1, d0, d1 = self.bboxes[s["key"]]["bbox"]
        else:
            # Fallback: full volume — used when allow_missing_bbox=True
            _, H, W, D = ct.shape
            h0, h1, w0, w1, d0, d1 = 0, H, 0, W, 0, D

        ct_crop  = ct[:,  h0:h1, w0:w1, d0:d1]
        seg_crop = seg[:, h0:h1, w0:w1, d0:d1]

        sample = {"image": ct_crop, "label": seg_crop, "filename": s["key"]}

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


def build_splits(cfg, seed=42, allow_missing_bbox: bool = False):
    """
    Returns (train_keys, val_keys) as lists of "<name>/<file>.npz" strings.
    Split is done per-dataset so each dataset contributes proportionally.

    If allow_missing_bbox=True, files without precomputed bboxes are still
    included (the dataset will fall back to a full-volume crop).
    """
    val_ratio = cfg["data"].get("val_ratio", 0.15)
    bbox_path = cfg["data"]["bbox_json"]
    with open(bbox_path) as f:
        bboxes = json.load(f)

    train_keys, val_keys = [], []
    for ds in cfg["data"]["datasets"]:
        name   = ds["name"]
        ct_dir = ds["ct_dir"]
        all_keys = [f"{name}/{fn}" for fn in get_file_list(ct_dir)]
        if allow_missing_bbox:
            files = all_keys
        else:
            files = [k for k in all_keys if k in bboxes]
        tr, vl = get_random_split(files, val_ratio=val_ratio, seed=seed)
        train_keys.extend(tr)
        val_keys.extend(vl)

    return train_keys, val_keys
