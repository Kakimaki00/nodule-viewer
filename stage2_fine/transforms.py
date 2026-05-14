"""
Stage 2 Fine — Transforms (256³ nodule crop)
=============================================
Input dict keys: "image" (1,H,W,D)  "label" (1,H,W,D) binary {0,1}

Val : resize to 256³ only.
Train: resize + aggressive augmentation (the crop is already lung-bounded,
       so spatial augmentation can be stronger than in Stage 1).
"""

from monai.transforms import (
    Compose,
    EnsureTyped,
    RandAdjustContrastd,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandRotate90d,
    RandRotated,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandZoomd,
    Resized,
)

KEYS = ["image", "label"]
_DEFAULT_TARGET_SIZE = (256, 256, 256)


def _target(preproc_cfg):
    cfg = preproc_cfg or {}
    return tuple(cfg.get("target_size", list(_DEFAULT_TARGET_SIZE)))


def _resize(target_size):
    return Resized(keys=KEYS, spatial_size=target_size, mode=["trilinear", "nearest"])


def get_val_transforms(preproc_cfg=None):
    return Compose([
        _resize(_target(preproc_cfg)),
        EnsureTyped(keys=KEYS, dtype="float32", track_meta=False),
    ])


def get_train_transforms(preproc_cfg=None):
    t = _target(preproc_cfg)
    return Compose([
        _resize(t),
        RandFlipd(keys=KEYS, prob=0.5, spatial_axis=0),
        RandFlipd(keys=KEYS, prob=0.5, spatial_axis=1),
        RandFlipd(keys=KEYS, prob=0.5, spatial_axis=2),
        RandRotate90d(keys=KEYS, prob=0.5, max_k=3, spatial_axes=(0, 1)),
        RandRotate90d(keys=KEYS, prob=0.5, max_k=3, spatial_axes=(0, 2)),
        RandRotate90d(keys=KEYS, prob=0.5, max_k=3, spatial_axes=(1, 2)),
        RandRotated(keys=KEYS, range_x=0.3, range_y=0.3, range_z=0.3,
                    prob=0.5, mode=["bilinear", "nearest"], padding_mode="zeros"),
        RandZoomd(keys=KEYS, prob=0.4, min_zoom=0.85, max_zoom=1.15,
                  mode=["trilinear", "nearest"], padding_mode="constant", keep_size=True),
        RandScaleIntensityd(keys=["image"], factors=0.2,        prob=0.5),
        RandShiftIntensityd(keys=["image"], offsets=0.15,       prob=0.5),
        RandGaussianNoised( keys=["image"], prob=0.3, mean=0.0, std=0.05),
        RandGaussianSmoothd(keys=["image"], prob=0.2,
                            sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0)),
        RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.5), retain_stats=True),
        EnsureTyped(keys=KEYS, dtype="float32", track_meta=False),
    ])
