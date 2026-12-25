from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OffsetFieldLoss(nn.Module):
    """Instance-balanced loss for the unchanged two-channel offset output."""

    def __init__(self, weights: dict):
        super().__init__()
        self.weights = weights

    def forward(self, prediction: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor, valid: torch.Tensor,
                instance_weight: torch.Tensor) -> tuple[torch.Tensor, dict]:
        eps = 1e-6
        fg_weight = instance_weight.expand_as(prediction)
        valid2 = valid.expand_as(prediction)
        mask2 = mask.expand_as(prediction)

        pred_mag = torch.linalg.vector_norm(prediction, dim=1, keepdim=True).clamp_min(eps)
        target_mag = torch.linalg.vector_norm(target, dim=1, keepdim=True).clamp_min(eps)

        offset_map = F.smooth_l1_loss(prediction, target, reduction="none")
        offset = (offset_map * fg_weight).sum() / (fg_weight.sum() + eps)

        direction_mask = mask * (target_mag > 1.0)
        cosine = F.cosine_similarity(prediction, target, dim=1, eps=eps).unsqueeze(1)
        direction_weight = instance_weight * direction_mask
        direction = ((1.0 - cosine) * direction_weight).sum() / (direction_weight.sum() + eps)

        magnitude = (((pred_mag - target_mag) ** 2) * instance_weight).sum() / (
            instance_weight.sum() + eps
        )

        # Near-centroid pixels are crucial for a sharp, accurately located vote peak.
        scale = torch.sum(target_mag * instance_weight) / (instance_weight.sum() + eps)
        center_weight = torch.exp(-target_mag / (scale + eps)) * instance_weight
        centroid = (((pred_mag - target_mag) ** 2) * center_weight).sum() / (
            center_weight.sum() + eps
        )

        background = (1.0 - mask2) * valid2
        outside = (prediction.abs() * background).sum() / (background.sum() + eps)

        total = (
            self.weights["offset"] * offset
            + self.weights["direction"] * direction
            + self.weights["centroid"] * centroid
            + self.weights["magnitude"] * magnitude
            + self.weights["outside"] * outside
        )
        stats = {
            "total": total.detach(), "offset": offset.detach(),
            "direction": direction.detach(), "centroid": centroid.detach(),
            "magnitude": magnitude.detach(), "outside": outside.detach(),
        }
        return total, stats
