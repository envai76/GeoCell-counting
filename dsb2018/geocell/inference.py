from __future__ import annotations

import math

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, uniform_filter
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def tile_weight(size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    edge = np.minimum.reduce([xx + 1, yy + 1, size - xx, size - yy]).astype(np.float32)
    return np.maximum(edge / edge.max(), 1e-3)


@torch.no_grad()
def predict_full_image(model, image: np.ndarray, device: torch.device, tile_size: int,
                       stride: int, amp: bool = True) -> np.ndarray:
    original_h, original_w = image.shape
    h = max(tile_size, int(math.ceil(max(0, original_h - tile_size) / stride)) * stride + tile_size)
    w = max(tile_size, int(math.ceil(max(0, original_w - tile_size) / stride)) * stride + tile_size)
    padded = np.pad(image, ((0, h-original_h), (0, w-original_w)), mode="reflect")
    accum = np.zeros((2, h, w), np.float32)
    norm = np.zeros((h, w), np.float32)
    weight = tile_weight(tile_size)
    model.eval()
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            tile = torch.from_numpy(padded[y:y+tile_size, x:x+tile_size][None, None]).float().to(device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                pred = model(tile)[0].float().cpu().numpy()
            accum[:, y:y+tile_size, x:x+tile_size] += pred * weight
            norm[y:y+tile_size, x:x+tile_size] += weight
    return (accum / np.maximum(norm[None], 1e-6))[:, :original_h, :original_w]


def coherence_map(dx: np.ndarray, dy: np.ndarray, size: int = 7) -> np.ndarray:
    mag = np.sqrt(dx*dx + dy*dy) + 1e-8
    ux, uy = dx / mag, dy / mag
    return np.sqrt(uniform_filter(ux, size=size) ** 2 + uniform_filter(uy, size=size) ** 2)


def decode(offset: np.ndarray, cfg: dict) -> dict:
    dx, dy = offset
    h, w = dx.shape
    magnitude = np.sqrt(dx*dx + dy*dy)
    foreground = magnitude >= cfg["minimum_foreground_magnitude"]
    coherence = coherence_map(dx, dy)
    valid = foreground & (coherence >= cfg.get("coherence_threshold", 0.0))
    ys, xs = np.where(valid)
    vote_x = np.rint(xs + dx[ys, xs]).astype(int)
    vote_y = np.rint(ys + dy[ys, xs]).astype(int)
    inside = (vote_x >= 0) & (vote_x < w) & (vote_y >= 0) & (vote_y < h)
    vote_map = np.zeros((h, w), np.float32)
    np.add.at(vote_map, (vote_y[inside], vote_x[inside]), 1.0)
    smooth = gaussian_filter(vote_map, sigma=cfg["gaussian_sigma"])
    values = smooth[smooth > 0]
    threshold = float(values.mean() + cfg["threshold_std_factor"] * values.std()) if values.size else np.inf
    peaks = peak_local_max(smooth, min_distance=cfg["minimum_peak_distance"],
                           threshold_abs=threshold, exclude_border=False)
    markers = np.zeros((h, w), np.int32)
    for idx, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = idx
    labels = watershed(magnitude, markers=markers, mask=foreground) if len(peaks) else markers
    centroids = np.asarray([(x, y) for y, x in peaks], dtype=np.float32)
    return {"centroids": centroids, "count": len(centroids), "instances": labels,
            "vote_map": vote_map, "vote_smooth": smooth, "magnitude": magnitude,
            "foreground": foreground}

