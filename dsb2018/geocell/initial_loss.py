from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OffsetLoss(nn.Module):
    def __init__(self, weights: dict):
        super().__init__()
        self.weights = weights

    def forward(self, prediction: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
        eps = 1e-6
        mask2 = mask.expand_as(prediction)
        pred_mag = torch.sqrt((prediction ** 2).sum(1, keepdim=True) + eps)
        target_mag = torch.sqrt((target ** 2).sum(1, keepdim=True) + eps)
        offset = (F.smooth_l1_loss(prediction, target, reduction="none") * mask2).sum() / (mask2.sum() + eps)
        inside_values = target_mag[mask > 0]
        scale = inside_values.mean() if inside_values.numel() else target_mag.new_tensor(1.0)
        centroid_weight = torch.exp(-target_mag / (scale + eps)) * mask
        centroid = (((pred_mag - target_mag) ** 2) * centroid_weight).sum() / (centroid_weight.sum() + eps)
        magnitude = (((pred_mag - target_mag) ** 2) * mask).sum() / (mask.sum() + eps)
        outside_mask = (1.0 - mask).expand_as(prediction)
        outside = (prediction.abs() * outside_mask).sum() / (outside_mask.sum() + eps)
        total = (self.weights["offset"] * offset + self.weights["centroid"] * centroid
                 + self.weights["magnitude"] * magnitude + self.weights["outside"] * outside)
        stats = {"total": total.detach(), "offset": offset.detach(), "centroid": centroid.detach(),
                 "magnitude": magnitude.detach(), "outside": outside.detach()}
        return total, stats

