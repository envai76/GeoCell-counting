"""
Point-and-scale offset targets, generated on the fly from a list of points.

This is the same construction as the tile-preparation notebooks of the paper
(radius_sensitivity/support_radius/01_prepare_tiles.ipynb): every pixel whose nearest
point is within `radius` px is "supported" and receives the vector towards that
point; supported pixels are weighted so that every point contributes equally.
A k-d tree replaces the dense distance array, so a 256x256 tile takes ~10 ms.

No dependency on the rest of the project, so both the RGC and the DSB2018
experiments can use it.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def make_targets(local_points, radius=25.0, max_offset=50.0, size=256):
    """Return offset (2,H,W), mask (1,H,W), valid (1,H,W), weight (1,H,W) as float32.

    local_points: (N,2) array of (x, y) in tile coordinates; points slightly
    outside the tile are allowed (they make border fragments point across the
    tile edge, as in the paper).
    """
    pts = np.asarray(local_points, np.float32).reshape(-1, 2)
    offset = np.zeros((2, size, size), np.float32)
    mask = np.zeros((1, size, size), np.float32)
    valid = np.ones((1, size, size), np.float32)
    weight = np.zeros((1, size, size), np.float32)
    if len(pts) == 0:
        return offset, mask, valid, weight

    yy, xx = np.mgrid[:size, :size]
    grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)
    dist, owner = cKDTree(pts).query(grid, k=1)
    dist = dist.reshape(size, size)
    owner = owner.reshape(size, size)

    support = (dist <= radius) & (dist <= max_offset)
    if not support.any():
        return offset, mask, valid, weight
    ox = owner[support]
    offset[0][support] = pts[ox, 0] - xx[support]
    offset[1][support] = pts[ox, 1] - yy[support]
    mask[0][support] = 1.0

    counts = np.bincount(ox, minlength=len(pts)).astype(np.float32)
    per_point = np.zeros(len(pts), np.float32)
    nz = counts > 0
    per_point[nz] = 1.0 / counts[nz]
    w = per_point[ox]
    w *= support.sum() / max(float(w.sum()), 1e-12)   # same normalisation as the paper code
    weight[0][support] = w
    return offset, mask, valid, weight


def jitter_points(points, sigma, rng, clip_sigmas=3.0):
    """Displace every point by an independent 2-D Gaussian shift (sigma in pixels)."""
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if sigma <= 0 or len(pts) == 0:
        return pts.copy()
    shift = rng.normal(0.0, sigma, size=pts.shape)
    shift = np.clip(shift, -clip_sigmas * sigma, clip_sigmas * sigma)
    return (pts + shift).astype(np.float32)
