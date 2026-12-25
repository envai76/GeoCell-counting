from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR


class OffsetFieldModel(nn.Module):
    def __init__(self, in_channels: int = 1, feature_size: int = 48,
                 max_offset: float = 50.0):
        super().__init__()
        self.max_offset = max_offset
        self.backbone = SwinUNETR(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=feature_size,
            feature_size=feature_size,
            depths=(2, 2, 2, 2),
            num_heads=(3, 6, 12, 24),
            patch_size=2,
            window_size=8,
            use_checkpoint=False,
        )
        self.refinement = nn.Sequential(
            nn.Conv2d(feature_size, feature_size, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_size, feature_size, 3, padding=1),
        )
        self.offset_head = nn.Sequential(
            nn.Conv2d(feature_size, feature_size, 3, padding=1, bias=False),
            nn.InstanceNorm2d(feature_size),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_size, feature_size // 2, 3, padding=1, bias=False),
            nn.InstanceNorm2d(feature_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_size // 2, 2, 1),
        )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.backbone(image)
        features = features + self.refinement(features)
        return torch.tanh(self.offset_head(features)) * self.max_offset

