from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import image_path, load_instances, pad_to_minimum, read_gray


def instance_balanced_offset_target(instance_map: np.ndarray) -> tuple[np.ndarray, ...]:
    """Build the same 2-D centroid-offset target with per-instance balancing.

    Negative labels are ignored crop fragments. They contribute neither foreground
    nor background loss. Positive instances each receive equal total weight.
    """
    h, w = instance_map.shape
    offset = np.zeros((2, h, w), dtype=np.float32)
    foreground = (instance_map > 0).astype(np.float32)[None]
    valid = (instance_map >= 0).astype(np.float32)[None]
    weights = np.zeros((1, h, w), dtype=np.float32)
    centroids = []

    ids = np.unique(instance_map)
    ids = ids[ids > 0]
    for instance_id in ids:
        ys, xs = np.where(instance_map == instance_id)
        if not len(xs):
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        offset[0, ys, xs] = cx - xs
        offset[1, ys, xs] = cy - ys
        weights[0, ys, xs] = 1.0 / len(xs)
        centroids.append((cx, cy))

    # Preserve the familiar foreground-scale of the original loss while making
    # the total contribution of every retained nucleus equal.
    fg = foreground > 0
    if fg.any():
        weights[fg] *= float(fg.sum()) / max(float(weights[fg].sum()), 1e-6)
    return offset, foreground, valid, weights, np.asarray(centroids, np.float32).reshape(-1, 2)


class DSB2018OffsetDataset(Dataset):
    """Offset-only dataset with nucleus-aware crops and ignored border fragments."""

    def __init__(self, root: str, split_file: str, split: str, tile_size: int = 256,
                 augment: bool = False, repeats: int = 1,
                 nucleus_centered_probability: float = 0.7):
        self.root = Path(root)
        with open(split_file, "r", encoding="utf-8") as f:
            self.ids = json.load(f)[split]
        self.tile_size = tile_size
        self.augment = augment
        self.repeats = repeats
        self.nucleus_centered_probability = nucleus_centered_probability

    def __len__(self) -> int:
        return len(self.ids) * self.repeats

    def _crop_origin(self, instances: np.ndarray) -> tuple[int, int]:
        h, w = instances.shape
        if self.augment and random.random() < self.nucleus_centered_probability:
            ids = np.unique(instances)
            ids = ids[ids > 0]
            if len(ids):
                chosen = int(random.choice(ids.tolist()))
                ys, xs = np.where(instances == chosen)
                cy, cx = int(round(ys.mean())), int(round(xs.mean()))
                # Put the chosen center in the central half of the crop.
                target_y = random.randint(self.tile_size // 4, 3 * self.tile_size // 4)
                target_x = random.randint(self.tile_size // 4, 3 * self.tile_size // 4)
                y = int(np.clip(cy - target_y, 0, h - self.tile_size))
                x = int(np.clip(cx - target_x, 0, w - self.tile_size))
                return y, x
        if self.augment:
            return random.randint(0, h - self.tile_size), random.randint(0, w - self.tile_size)
        return (h - self.tile_size) // 2, (w - self.tile_size) // 2

    def __getitem__(self, index: int) -> dict:
        sample_id = self.ids[index % len(self.ids)]
        sample_dir = self.root / sample_id
        image = pad_to_minimum(read_gray(image_path(sample_dir)), self.tile_size, image=True)
        instances = pad_to_minimum(load_instances(sample_dir), self.tile_size)
        y, x = self._crop_origin(instances)
        image = image[y:y+self.tile_size, x:x+self.tile_size]
        instances = instances[y:y+self.tile_size, x:x+self.tile_size].copy()

        # Ignore partial nuclei instead of incorrectly teaching their pixels to be background.
        border_ids = np.unique(np.concatenate([
            instances[0], instances[-1], instances[:, 0], instances[:, -1]
        ]))
        for border_id in border_ids:
            if border_id > 0:
                instances[instances == border_id] = -1

        if self.augment:
            if random.random() < 0.5:
                image, instances = np.fliplr(image), np.fliplr(instances)
            if random.random() < 0.5:
                image, instances = np.flipud(image), np.flipud(instances)
            k = random.randrange(4)
            image, instances = np.rot90(image, k), np.rot90(instances, k)
            if random.random() < 0.4:
                gamma = random.uniform(0.7, 1.5)
                image = np.power(np.clip(image, 0, 1), gamma)
            if random.random() < 0.4:
                gain = random.uniform(0.8, 1.2)
                bias = random.uniform(-0.1, 0.1)
                image = np.clip(image * gain + bias, 0, 1)
            if random.random() < 0.25:
                image = np.clip(image + np.random.normal(0, random.uniform(0.005, 0.03), image.shape), 0, 1)

        image = np.ascontiguousarray(image, dtype=np.float32)
        instances = np.ascontiguousarray(instances)
        offset, foreground, valid, weights, centroids = instance_balanced_offset_target(instances)
        return {
            "image": torch.from_numpy(image[None]).float(),
            "offset": torch.from_numpy(offset).float(),
            "mask": torch.from_numpy(foreground).float(),
            "valid": torch.from_numpy(valid).float(),
            "instance_weight": torch.from_numpy(weights).float(),
            "count": torch.tensor(len(centroids), dtype=torch.float32),
            "sample_id": sample_id,
        }
