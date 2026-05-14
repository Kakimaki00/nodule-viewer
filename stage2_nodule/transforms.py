"""
Stage 2 — Lung + Nodule Segmentation Transforms (3D volumetric)
================================================================
Operates on full 3D volumes loaded by NoduleVolumeDataset:

    image : (1, H, W, D)  float32  CT volume
    label : (1, H, W, D)  float32  class index  {0=background, 1=lung, 2=nodule}

Volumes are resized to a fixed target_size (default 128×128×128) so
batching works without padding. All spatial augmentations cover all three
axes; intensity augmentations apply to 'image' only.

The label uses nearest-neighbour interpolation throughout so class indices
are never blended (no fractional values appear after resize/rotate/zoom).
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
_DEFAULT_TARGET_SIZE = (128, 128, 128)


def _sizes(preproc_cfg: dict):
    cfg = preproc_cfg or {}
    return tuple(cfg.get("target_size", list(_DEFAULT_TARGET_SIZE)))


def _resize_to_target(target_size):
    """Resize (1,H,W,D) image and (2,H,W,D) label to target_size."""
    return Resized(
        keys=KEYS,
        spatial_size=target_size,
        mode=["trilinear", "nearest"],
    )


def _flip_augmentations():
    """Axis-aligned flips and 90° rotations in all three planes."""
    return [
        RandFlipd(keys=KEYS, prob=0.5, spatial_axis=0),
        RandFlipd(keys=KEYS, prob=0.5, spatial_axis=1),
        RandFlipd(keys=KEYS, prob=0.5, spatial_axis=2),
        RandRotate90d(keys=KEYS, prob=0.5, max_k=3, spatial_axes=(0, 1)),
        RandRotate90d(keys=KEYS, prob=0.5, max_k=3, spatial_axes=(0, 2)),
        RandRotate90d(keys=KEYS, prob=0.5, max_k=3, spatial_axes=(1, 2)),
    ]


def _rotation_augmentation():
    """Continuous small rotations (±15° ≈ 0.26 rad) around all three axes."""
    return RandRotated(
        keys=KEYS,
        range_x=0.26,
        range_y=0.26,
        range_z=0.26,
        prob=0.5,
        mode=["bilinear", "nearest"],
        padding_mode="zeros",
    )


def _zoom_augmentation():
    return RandZoomd(
        keys=KEYS,
        prob=0.4,
        min_zoom=0.9,
        max_zoom=1.10,
        mode=["trilinear", "nearest"],
        padding_mode="constant",
        keep_size=True,
    )


def _intensity_augmentations():
    return [
        RandScaleIntensityd(keys=["image"], factors=0.15,        prob=0.4),
        RandShiftIntensityd(keys=["image"], offsets=0.10,        prob=0.4),
        RandGaussianNoised( keys=["image"], prob=0.3, mean=0.0, std=0.05),
        RandGaussianSmoothd(keys=["image"], prob=0.2,
                            sigma_x=(0.5, 0.5), sigma_y=(0.5, 0.5),
                            sigma_z=(0.5, 0.5), approx="erf"),
        RandAdjustContrastd(keys=["image"], prob=0.3,
                            gamma=(0.75, 1.4), retain_stats=True),
    ]


def get_train_transforms(preproc_cfg: dict = None):
    target_size = _sizes(preproc_cfg)
    return Compose(
        [_resize_to_target(target_size)]
        + _flip_augmentations()
        + [_rotation_augmentation(), _zoom_augmentation()]
        + _intensity_augmentations()
        + [EnsureTyped(keys=KEYS, dtype="float32", track_meta=False)]
    )


def get_val_transforms(preproc_cfg: dict = None):
    target_size = _sizes(preproc_cfg)
    return Compose([
        _resize_to_target(target_size),
        EnsureTyped(keys=KEYS, dtype="float32", track_meta=False),
    ])
