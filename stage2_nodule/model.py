"""
Stage 2 — Nodule Model: SegResNet (3D multi-label)
===================================================
3D SegResNet with out_channels=2:
    channel 0 → lung mask   (sigmoid binary)
    channel 1 → nodule mask (sigmoid binary)

Input:  (B, 1, H, W, D)  — full 3D CT volume resized to target_size
Output: (B, 2, H, W, D)  — both channels trained simultaneously with
                            multi-label DiceCELoss (sigmoid, not softmax)
"""

import torch.nn as nn
from monai.networks.nets import SegResNet


def build_model(cfg: dict) -> nn.Module:
    model = SegResNet(
        spatial_dims = cfg.get("spatial_dims", 2),
        in_channels  = cfg["in_channels"],
        out_channels = cfg["out_channels"],   # 2 for lung + nodule
        init_filters = cfg["init_filters"],
        blocks_down  = tuple(cfg["blocks_down"]),
        blocks_up    = tuple(cfg["blocks_up"]),
        dropout_prob = cfg["dropout_prob"],
    )
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import torch, yaml

    with open("configs/nodule.yaml") as f:
        full_cfg = yaml.safe_load(f)

    model = build_model(full_cfg["model"])
    print(f"SegResNet (nodule)  params: {count_parameters(model):,}")

    x = torch.randn(1, 1, 256, 256)
    with torch.no_grad():
        y = model(x)
    print(f"Input : {tuple(x.shape)}")
    print(f"Output: {tuple(y.shape)}  (lung ch0, nodule ch1)")
    assert y.shape == (1, 2, 256, 256), f"Expected (1,2,256,256), got {y.shape}"
    print("PASSED")
