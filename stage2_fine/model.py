"""
Stage 2 Fine — Nodule Model
=============================
Larger SegResNet for high-resolution (256³) nodule segmentation.

Input : (B, 1, 256, 256, 256)
Output: (B, 2, 256, 256, 256)   softmax — class 0=background  class 1=nodule
"""

import torch.nn as nn
from monai.networks.nets import SegResNet


def build_model(cfg: dict) -> nn.Module:
    return SegResNet(
        spatial_dims = cfg.get("spatial_dims", 3),
        in_channels  = cfg.get("in_channels",  1),
        out_channels = cfg.get("out_channels", 2),
        init_filters = cfg.get("init_filters", 32),
        blocks_down  = tuple(cfg.get("blocks_down", [1, 2, 2, 4, 4])),
        blocks_up    = tuple(cfg.get("blocks_up",   [1, 1, 1, 1])),
        dropout_prob = cfg.get("dropout_prob", 0.1),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import torch, yaml

    cfg = yaml.safe_load(open("configs/fine_nodule.yaml"))["model"]
    model = build_model(cfg)
    print(f"Stage 2 Fine SegResNet  params: {count_parameters(model):,}")

    x = torch.randn(1, 1, 256, 256, 256)
    with torch.no_grad():
        y = model(x)
    print(f"Input : {tuple(x.shape)}")
    print(f"Output: {tuple(y.shape)}")
    assert y.shape == (1, 2, 256, 256, 256)
    print("PASSED")
