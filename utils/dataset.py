"""
NpzDataset — base loader for the NSCLC Radiomics NPZ files.

NPZ structure:
    ct['data']   : (1, H, W, D)  float32  [0, 1]
    ct['affine'] : (4, 4)        float64
    seg['data']  : (2, H, W, D)  float32  {0, 1}
                   channel 0 = lung mask
                   channel 1 = nodule mask (currently empty)
"""

import ast
import os
import re
import struct
import zipfile
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


def _read_npy_header(f):
    """Parse shape from an open NPY file object without reading array data."""
    f.read(6)                                          # \x93NUMPY magic + 2 bytes
    ver_major = struct.unpack("B", f.read(1))[0]
    f.read(1)                                          # ver_minor
    hlen = (struct.unpack("<H", f.read(2))[0] if ver_major == 1
            else struct.unpack("<I", f.read(4))[0])
    header = f.read(hlen).decode("latin1")
    m = re.search(r"'shape'\s*:\s*(\([^)]*\))", header)
    return ast.literal_eval(m.group(1)) if m else None


def _npz_shape(filepath, key="data"):
    """
    Read array shape from an NPZ (zip) or plain NPY file without loading data.

    Parameters
    ----------
    filepath : str  path to .npz or .npy file
    key      : str or None
        Array key inside the NPZ (e.g. "data").  Pass None for plain .npy.
    """
    if key is None:                        # plain .npy
        with open(filepath, "rb") as f:
            return _read_npy_header(f)
    else:                                  # compressed .npz (zip archive)
        with zipfile.ZipFile(filepath) as zf:
            with zf.open(key + ".npy") as f:
                return _read_npy_header(f)


CT_DIR  = os.path.join("processed", "nsclc_radiomics", "ct")
SEG_DIR = os.path.join("processed", "nsclc_radiomics", "seg")


def get_all_filenames(ct_dir=CT_DIR):
    return sorted(f for f in os.listdir(ct_dir) if f.endswith(".npz"))


def get_splits(filenames, val_idx=0):
    """Leave-one-out split. val_idx selects which case is the val set."""
    val   = [filenames[val_idx]]
    train = [f for i, f in enumerate(filenames) if i != val_idx]
    return train, val


def get_random_split(filenames, val_ratio=0.2, seed=42):
    """
    Shuffle-and-split for larger datasets (e.g. 520 cases).
    Returns (train_files, val_files).
    """
    import random
    rng = random.Random(seed)
    files = list(filenames)
    rng.shuffle(files)
    n_val = max(1, round(len(files) * val_ratio))
    return files[n_val:], files[:n_val]


class LungNpzDataset(Dataset):
    """
    Returns dicts with keys: 'image', 'label', 'affine', 'filename'.

    image : np.ndarray (1, H, W, D)  float32  CT volume
    label : np.ndarray (1, H, W, D)  float32  lung mask (channel 0 of seg)
    affine: np.ndarray (4, 4)        float64  voxel-to-world affine
    """

    def __init__(self, root_dir, ct_dir, seg_dir, transform=None, filenames=None):
        self.ct_dir   = os.path.join(root_dir, ct_dir)
        self.seg_dir  = os.path.join(root_dir, seg_dir)
        self.transform = transform
        self.filenames = (
            filenames if filenames is not None
            else get_all_filenames(self.ct_dir)
        )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        ct  = np.load(os.path.join(self.ct_dir,  fname))
        seg = np.load(os.path.join(self.seg_dir, fname))

        image  = ct["data"].astype(np.float32)        # (1, H, W, D)
        label  = seg["data"][[0]].astype(np.float32)  # (1, H, W, D)  lung channel
        affine = ct["affine"]                          # (4, 4)

        sample = {"image": image, "label": label, "affine": affine, "filename": fname}

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


class LungSliceDirDataset(Dataset):
    """
    Reads pre-extracted 2D slices saved by scripts/prepare_slices.py.

    Each slice is a standalone .npy file at the model's target_size, so
    __getitem__ just opens one tiny file (~65 KB) and applies augmentation.
    No resize, no mmap indexing, no volume decompression at training time.

    File naming convention (written by prepare_slices.py):
        <ct_slice_dir>/<stem>_z<zzzz>.npy   float32  (1, H, W)
        <seg_slice_dir>/<stem>_z<zzzz>.npy  float32  (1, H, W)

    Parameters
    ----------
    ct_slice_dir  : str  directory containing CT slice .npy files
    seg_slice_dir : str  directory containing seg slice .npy files
    transform     : callable, optional  augmentation pipeline (no Resized needed)
    filenames     : list[str], optional  volume filenames to include (e.g. train split).
                    If None, all slices in ct_slice_dir are used.
    """

    def __init__(self, ct_slice_dir, seg_slice_dir, transform=None, filenames=None):
        self.transform = transform
        seg_dir = Path(seg_slice_dir)

        all_ct = sorted(Path(ct_slice_dir).glob("*.npy"))

        # Filter to the requested volume stems when a split is provided.
        if filenames is not None:
            stems = {f.replace(".npz", "") for f in filenames}
            all_ct = [p for p in all_ct
                      if "_z" in p.stem and p.stem.rsplit("_z", 1)[0] in stems]

        self._pairs = []
        skipped = []
        for ct_path in all_ct:
            seg_path = seg_dir / ct_path.name
            if not seg_path.exists():
                skipped.append(ct_path.name)
                continue
            self._pairs.append((str(ct_path), str(seg_path)))

        if skipped:
            print(f"  [WARNING] Missing seg for {len(skipped)} slice(s) "
                  f"(e.g. {skipped[0]})", flush=True)

        print(f"  LungSliceDirDataset: {len(self._pairs)} slices", flush=True)

    def __len__(self):
        return len(self._pairs)

    def __getitem__(self, idx):
        ct_path, seg_path = self._pairs[idx]
        image = np.load(ct_path)   # (1, H, W) float32
        label = np.load(seg_path)  # (1, H, W) float32
        sample = {"image": image, "label": label}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def load_raw_pair(ct_dir, seg_dir, filename):
    """Utility: load one CT/SEG pair as numpy arrays (no transforms)."""
    ct  = np.load(os.path.join(ct_dir,  filename))
    seg = np.load(os.path.join(seg_dir, filename))
    image  = ct["data"].astype(np.float32)
    label  = seg["data"][[0]].astype(np.float32)
    affine = ct["affine"]
    return image, label, affine


class LungSliceDataset(Dataset):
    """
    2D axial-slice dataset for Stage 1 coarse training.

    Fast path (recommended): run scripts/prepare_mmap.py once to convert
    compressed NPZ files to uncompressed NPY.  Pass ct_mmap_dir / seg_mmap_dir
    and each __getitem__ memory-maps only the needed OS pages (~4 KB per slice).

    Slow fallback: if mmap dirs are not given, each __getitem__ decompresses
    the full volume (~400 MB) for every slice — only use for debugging.

    Returns dicts with keys:
        image : np.ndarray (1, H, W)  float32  single CT axial slice
        label : np.ndarray (1, H, W)  float32  lung mask axial slice
    """

    def __init__(self, root_dir, ct_dir, seg_dir,
                 transform=None, filenames=None,
                 ct_mmap_dir=None, seg_mmap_dir=None):
        self.ct_dir    = os.path.join(root_dir, ct_dir)
        self.seg_dir   = os.path.join(root_dir, seg_dir)
        self.transform = transform

        # mmap dirs override compressed NPZ access
        self._ct_mmap  = str(ct_mmap_dir)  if ct_mmap_dir  else None
        self._seg_mmap = str(seg_mmap_dir) if seg_mmap_dir else None
        self._use_mmap = bool(self._ct_mmap and self._seg_mmap
                              and os.path.isdir(self._ct_mmap)
                              and os.path.isdir(self._seg_mmap))

        fnames = filenames if filenames is not None else get_all_filenames(self.ct_dir)

        # Build index — read shape from NPY header (mmap) or NPZ header (npz).
        # Either way no volume data is decompressed at init time.
        # Pairs where the seg counterpart is missing or shapes don't match are skipped.
        self._index = []
        skipped = []
        for fname in fnames:
            stem = fname.replace(".npz", "")
            try:
                if self._use_mmap:
                    ct_npy  = os.path.join(self._ct_mmap,  f"{stem}.npy")
                    seg_npy = os.path.join(self._seg_mmap, f"{stem}.npy")
                    if not os.path.exists(ct_npy):
                        raise FileNotFoundError(f"CT mmap missing: {ct_npy}")
                    if not os.path.exists(seg_npy):
                        raise FileNotFoundError(f"seg mmap missing: {seg_npy}")
                    ct_shape  = _npz_shape(ct_npy,  key=None)
                    seg_shape = _npz_shape(seg_npy, key=None)
                else:
                    ct_npz  = os.path.join(self.ct_dir,  fname)
                    seg_npz = os.path.join(self.seg_dir, fname)
                    if not os.path.exists(seg_npz):
                        raise FileNotFoundError(f"seg NPZ missing: {seg_npz}")
                    ct_shape  = _npz_shape(ct_npz)
                    seg_shape = _npz_shape(seg_npz)

                if ct_shape[-1] != seg_shape[-1]:
                    raise ValueError(
                        f"depth mismatch: CT D={ct_shape[-1]}  seg D={seg_shape[-1]}"
                    )

            except Exception as exc:
                skipped.append((fname, str(exc)))
                continue

            D = ct_shape[-1]
            for z in range(D):
                self._index.append((stem, z))

        if skipped:
            print(f"  [WARNING] Skipped {len(skipped)} invalid CT/seg pair(s):", flush=True)
            for fname, reason in skipped:
                print(f"    {fname}: {reason}", flush=True)

        mode = "mmap NPY" if self._use_mmap else "compressed NPZ (slow)"
        print(f"  LungSliceDataset: {len(self._index)} slices  [{mode}]", flush=True)

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx):
        stem, z = self._index[idx]

        if self._use_mmap:
            ct_arr  = np.load(os.path.join(self._ct_mmap,  f"{stem}.npy"), mmap_mode="r")
            seg_arr = np.load(os.path.join(self._seg_mmap, f"{stem}.npy"), mmap_mode="r")
            image_sl = np.array(ct_arr[:,  :, :, z], dtype=np.float32)  # (1, H, W)
            label_sl = np.array(seg_arr[:, :, :, z], dtype=np.float32)  # (1, H, W)
        else:
            fname = stem + ".npz"
            ct  = np.load(os.path.join(self.ct_dir,  fname))
            seg = np.load(os.path.join(self.seg_dir, fname))
            image_sl = ct["data"].astype(np.float32)[:, :, :, z]         # (1, H, W)
            label_sl = seg["data"][[0]].astype(np.float32)[:, :, :, z]   # (1, H, W)

        sample = {"image": image_sl, "label": label_sl}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


# ── Multi-label datasets (lung + nodule, 2-channel label) ─────────────────────

class NoduleVolumeDataset(Dataset):
    """
    3D volumetric dataset for 3-class lung + nodule segmentation.

    The NPZ seg has 2 mutually exclusive binary channels (no voxel is both):
        channel 0 = lung mask
        channel 1 = nodule mask

    These are merged into a single-channel class-index label:
        0 = background  (lung=0, nodule=0)
        1 = lung        (lung=1, nodule=0)
        2 = nodule      (lung=0, nodule=1)

    Returns:
        image : np.ndarray (1, H, W, D)  float32  CT volume
        label : np.ndarray (1, H, W, D)  float32  class index {0, 1, 2}
        affine: np.ndarray (4, 4)        float64

    Suitable for 3D SegResNet with out_channels=3 and softmax output.
    """

    def __init__(self, root_dir, ct_dir, seg_dir, transform=None, filenames=None):
        self.ct_dir    = os.path.join(root_dir, ct_dir)
        self.seg_dir   = os.path.join(root_dir, seg_dir)
        self.transform = transform

        candidates = filenames if filenames is not None else get_all_filenames(self.ct_dir)
        missing = [f for f in candidates
                   if not os.path.exists(os.path.join(self.seg_dir, f))]
        if missing:
            print(f"  [NoduleVolumeDataset] Skipping {len(missing)} CT(s) with no seg: "
                  f"{missing[0]}{' ...' if len(missing) > 1 else ''}", flush=True)
        self.filenames = [f for f in candidates if f not in set(missing)]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        ct  = np.load(os.path.join(self.ct_dir,  fname))
        seg = np.load(os.path.join(self.seg_dir, fname))

        image    = ct["data"].astype(np.float32)           # (1, H, W, D)
        seg_data = seg["data"].astype(np.float32)          # (2, H, W, D)
        affine   = ct["affine"]                            # (4, 4)

        # Merge mutually exclusive binary channels into a single class-index map.
        # lung=1 → class 1,  nodule=1 → class 2,  neither → class 0.
        label = (seg_data[0] + 2.0 * seg_data[1])[np.newaxis]  # (1, H, W, D)

        sample = {"image": image, "label": label, "affine": affine,
                  "filename": fname, "has_lung": True}

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


class LIDCNoduleDataset(Dataset):
    """
    LIDC-IDRI dataset for nodule segmentation.

    Seg NPZ contains a single-channel instance map (int16):
        0 = background
        1, 2, … = individual nodule instances

    Converted to 3-class label compatible with NoduleVolumeDataset:
        0 = background  (all non-nodule voxels)
        2 = nodule      (any instance > 0)
        (class 1 / lung is absent — no lung GT available)

    The sample dict includes ``has_lung=False`` so the training loss can
    skip the lung supervision term for these cases.

    Returns:
        image    : np.ndarray (1, H, W, D)  float32  CT volume
        label    : np.ndarray (1, H, W, D)  float32  class index {0, 2}
        has_lung : bool  False
        filename : str
    """

    CT_SUBDIR  = "ct_3d"
    SEG_SUBDIR = "nodule_inst_seg_3d"

    def __init__(self, root_dir, transform=None, filenames=None):
        self.ct_dir  = os.path.join(root_dir, self.CT_SUBDIR)
        self.seg_dir = os.path.join(root_dir, self.SEG_SUBDIR)
        self.transform = transform

        candidates = (filenames if filenames is not None
                      else get_all_filenames(self.ct_dir))
        missing = [f for f in candidates
                   if not os.path.exists(os.path.join(self.seg_dir, f))]
        if missing:
            print(f"  [LIDCNoduleDataset] Skipping {len(missing)} CT(s) with no seg.",
                  flush=True)
        self.filenames = [f for f in candidates if f not in set(missing)]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        ct  = np.load(os.path.join(self.ct_dir,  fname))
        seg = np.load(os.path.join(self.seg_dir, fname))

        image = ct["data"].astype(np.float32)               # (1, H, W, D)
        affine = ct.get("affine", np.eye(4))

        # Binarize instance map: any instance > 0 → class 2 (nodule)
        inst = seg["data"]                                   # (1, H, W, D) int16
        label = np.where(inst > 0, 2.0, 0.0).astype(np.float32)  # (1, H, W, D)

        sample = {"image": image, "label": label, "affine": affine,
                  "filename": fname, "has_lung": False}

        if self.transform is not None:
            sample = self.transform(sample)

        return sample


class NoduleSliceDataset(Dataset):
    """
    2D axial-slice dataset for lung + nodule multi-label training.

    Returns label shape (2, H, W):
        channel 0 = lung mask   (seg NPZ channel 0)
        channel 1 = nodule mask (seg NPZ channel 1)

    Loads directly from compressed NPZ files.
    """

    def __init__(self, root_dir, ct_dir, seg_dir,
                 transform=None, filenames=None):
        self.ct_dir    = os.path.join(root_dir, ct_dir)
        self.seg_dir   = os.path.join(root_dir, seg_dir)
        self.transform = transform

        fnames = filenames if filenames is not None else get_all_filenames(self.ct_dir)

        self._index = []
        skipped = []
        for fname in fnames:
            stem = fname.replace(".npz", "")
            seg_path = os.path.join(self.seg_dir, fname)
            ct_path  = os.path.join(self.ct_dir,  fname)
            try:
                if not os.path.exists(seg_path):
                    raise FileNotFoundError(f"seg NPZ missing: {seg_path}")
                ct_shape  = _npz_shape(ct_path)
                seg_shape = _npz_shape(seg_path)
                if ct_shape[-1] != seg_shape[-1]:
                    raise ValueError(
                        f"depth mismatch: CT D={ct_shape[-1]} seg D={seg_shape[-1]}"
                    )
            except Exception as exc:
                skipped.append((fname, str(exc)))
                continue
            D = ct_shape[-1]
            for z in range(D):
                self._index.append((stem, z))

        if skipped:
            print(f"  [WARNING] Skipped {len(skipped)} pair(s):", flush=True)
            for fname, reason in skipped:
                print(f"    {fname}: {reason}", flush=True)
        print(f"  NoduleSliceDataset: {len(self._index)} slices", flush=True)

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx):
        stem, z = self._index[idx]
        fname = stem + ".npz"
        ct  = np.load(os.path.join(self.ct_dir,  fname))
        seg = np.load(os.path.join(self.seg_dir, fname))
        image_sl = ct["data"].astype(np.float32)[:, :, :, z]           # (1, H, W)
        label_sl = seg["data"][[0, 1]].astype(np.float32)[:, :, :, z]  # (2, H, W)
        sample = {"image": image_sl, "label": label_sl}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


class NoduleSliceDirDataset(Dataset):
    """
    Fast 2D slice dataset using pre-extracted 2-channel seg slices.

    Run once:
        python scripts/prepare_slices.py --config configs/nodule.yaml \\
            --seg_channels 2 \\
            --seg_slice_dir processed/nsclc_radiomics/volumes/slices/seg2ch

    File layout:
        <ct_slice_dir>/<stem>_z<zzzz>.npy   float32  (1, H, W)
        <seg_slice_dir>/<stem>_z<zzzz>.npy  float32  (2, H, W)
    """

    def __init__(self, ct_slice_dir, seg_slice_dir, transform=None, filenames=None):
        self.transform = transform
        seg_dir = Path(seg_slice_dir)

        all_ct = sorted(Path(ct_slice_dir).glob("*.npy"))
        if filenames is not None:
            stems = {f.replace(".npz", "") for f in filenames}
            all_ct = [p for p in all_ct
                      if "_z" in p.stem and p.stem.rsplit("_z", 1)[0] in stems]

        self._pairs = []
        skipped = []
        for ct_path in all_ct:
            seg_path = seg_dir / ct_path.name
            if not seg_path.exists():
                skipped.append(ct_path.name)
                continue
            self._pairs.append((str(ct_path), str(seg_path)))

        if skipped:
            print(f"  [WARNING] Missing 2ch seg for {len(skipped)} slice(s) "
                  f"(e.g. {skipped[0]})", flush=True)
        print(f"  NoduleSliceDirDataset: {len(self._pairs)} slices", flush=True)

    def __len__(self):
        return len(self._pairs)

    def __getitem__(self, idx):
        ct_path, seg_path = self._pairs[idx]
        image = np.load(ct_path)   # (1, H, W) float32
        label = np.load(seg_path)  # (2, H, W) float32
        sample = {"image": image, "label": label}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
