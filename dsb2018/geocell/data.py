from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def image_path(sample_dir: Path) -> Path:
    candidates = list((sample_dir / "images").glob("*"))
    if not candidates:
        raise FileNotFoundError(f"No image found in {sample_dir / 'images'}")
    return candidates[0]


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, (1.0, 99.0))
    if hi <= lo:
        lo, hi = float(image.min()), float(image.max())
    return np.clip((image - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def load_instances(sample_dir: Path) -> np.ndarray:
    paths = sorted((sample_dir / "masks").glob("*.png"))
    image = read_gray(image_path(sample_dir))
    labels = np.zeros(image.shape, dtype=np.int32)
    for instance_id, path in enumerate(paths, start=1):
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        labels[mask > 0] = instance_id
    return labels


def offset_target(instance_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = instance_map.shape
    offset = np.zeros((2, h, w), dtype=np.float32)
    centroids = []
    for instance_id in np.unique(instance_map):
        if instance_id == 0:
            continue
        ys, xs = np.where(instance_map == instance_id)
        if len(xs) == 0:
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        offset[0, ys, xs] = cx - xs
        offset[1, ys, xs] = cy - ys
        centroids.append((cx, cy))
    foreground = (instance_map > 0).astype(np.float32)[None]
    return offset, foreground, np.asarray(centroids, dtype=np.float32)


def pad_to_minimum(array: np.ndarray, size: int, image: bool = False) -> np.ndarray:
    h, w = array.shape[-2:]
    ph, pw = max(0, size - h), max(0, size - w)
    if ph == 0 and pw == 0:
        return array
    pads = ((0, ph), (0, pw)) if array.ndim == 2 else ((0, 0), (0, ph), (0, pw))
    return np.pad(array, pads, mode="reflect" if image else "constant")


class DSB2018Dataset(Dataset):
    def __init__(self, root: str, split_file: str, split: str, tile_size: int = 256,
                 augment: bool = False, repeats: int = 1):
        self.root = Path(root)
        with open(split_file, "r", encoding="utf-8") as f:
            self.ids = json.load(f)[split]
        self.tile_size = tile_size
        self.augment = augment
        self.repeats = repeats

    def __len__(self) -> int:
        return len(self.ids) * self.repeats

    def __getitem__(self, index: int) -> dict:
        sample_id = self.ids[index % len(self.ids)]
        sample_dir = self.root / sample_id
        image = read_gray(image_path(sample_dir))
        instances = load_instances(sample_dir)
        image = pad_to_minimum(image, self.tile_size, image=True)
        instances = pad_to_minimum(instances, self.tile_size)
        h, w = image.shape

        if self.augment:
            y = random.randint(0, h - self.tile_size)
            x = random.randint(0, w - self.tile_size)
        else:
            y, x = (h - self.tile_size) // 2, (w - self.tile_size) // 2
        image = image[y:y+self.tile_size, x:x+self.tile_size]
        instances = instances[y:y+self.tile_size, x:x+self.tile_size]

        # A cropped fragment must not acquire a false centroid inside the tile.
        # Ignore instances cut by a crop boundary during supervision.
        border_ids = np.unique(np.concatenate([instances[0], instances[-1],
                                                instances[:, 0], instances[:, -1]]))
        for border_id in border_ids:
            if border_id != 0:
                instances[instances == border_id] = 0

        if self.augment:
            if random.random() < 0.5:
                image, instances = np.fliplr(image), np.fliplr(instances)
            if random.random() < 0.5:
                image, instances = np.flipud(image), np.flipud(instances)
            k = random.randrange(4)
            image, instances = np.rot90(image, k), np.rot90(instances, k)
            if random.random() < 0.3:
                gain = random.uniform(0.85, 1.15)
                bias = random.uniform(-0.08, 0.08)
                image = np.clip(image * gain + bias, 0, 1)

        image = np.ascontiguousarray(image)
        instances = np.ascontiguousarray(instances)
        offset, foreground, centroids = offset_target(instances)
        return {
            "image": torch.from_numpy(image[None]).float(),
            "offset": torch.from_numpy(offset).float(),
            "mask": torch.from_numpy(foreground).float(),
            "count": torch.tensor(len(centroids), dtype=torch.float32),
            "sample_id": sample_id,
        }
