"""
Click-displacement experiment: retrain with every training click moved by Gaussian noise
(standard deviation sigma pixels per axis), evaluate on the undisplaced test points.
"""
from __future__ import annotations

import json
import random
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "rgc"))   # geocell_rgc.py
sys.path.insert(0, str(HERE))

import geocell_rgc as G                        # noqa: E402
from point_targets import jitter_points, make_targets   # noqa: E402

RESULTS = G.RESULTS / "click_displacement"
PAPER_CKPT = G.RUNS / "rgc_structured_geocell" / "checkpoints" / "best_loss.pt"
TILE = G.TILE_SIZE
UM_PER_PX = 318.0 / 1400.0                    # ~0.227 um per pixel (paper: 1400 px ~ 318 um)


# ----------------------------------------------------------------------------
# Setup check
# ----------------------------------------------------------------------------
def check_setup() -> None:
    needed = {
        "tile index": G.TILE_INDEX, "manifest": G.MANIFEST_PATH,
        "frozen decoder config": G.FROZEN_CONFIG_PATH,
        "stage-1 init checkpoint (RGC-Approx model)": G.BASELINE_INIT,
        "paper checkpoint": PAPER_CKPT,
    }
    ok = True
    for name, path in needed.items():
        exists = Path(path).exists()
        ok &= exists
        print(("OK      " if exists else "MISSING ") + f"{name}: {path}")
    print("CUDA available:", torch.cuda.is_available(),
          "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
    if not ok:
        raise FileNotFoundError("Fix the missing paths above (or set GEOCELL_PROJECT).")


# ----------------------------------------------------------------------------
# Training / evaluation of one arm (re-uses the paper training code unchanged)
# ----------------------------------------------------------------------------
def run_arm(tag, index_csv, seed=11, init_checkpoint=None, stage1_epochs=7,
            stage2_epochs=9, dataset_factory=None) -> Path:
    """Stage 1 (7 epochs) -> stage 2 (9 epochs), exactly as run_pipeline.py.

    Resumable: if the kernel dies, call again with the same arguments.
    Returns the stage-2 best_loss checkpoint (the paper's selection rule).
    """
    init = init_checkpoint or G.BASELINE_INIT
    s1 = G.RUNS / f"noise_{tag}_stage1"
    s2 = G.RUNS / f"noise_{tag}_stage2"
    original = G.PreparedTileDataset
    if dataset_factory is not None:
        G.PreparedTileDataset = dataset_factory       # train_stage looks this name up at call time
    try:
        G.train_stage(stage=1, tile_index=index_csv, init_checkpoint=init, out_dir=s1,
                      seed=seed, stop_after=stage1_epochs)
        G.train_stage(stage=2, tile_index=index_csv,
                      init_checkpoint=s1 / "checkpoints" / "best_loss.pt", out_dir=s2,
                      seed=seed, stop_after=stage2_epochs)
    finally:
        G.PreparedTileDataset = original
    return s2 / "checkpoints" / "best_loss.pt"


def evaluate_arm(tag, checkpoint, splits=("test",)) -> Path:
    """Frozen paper decoder on the clean test points. Skips if already done."""
    out = RESULTS / tag
    if (out / "summary_geocell.csv").exists():
        print("already evaluated:", out)
        return out
    G.evaluate_geocell_checkpoint(Path(checkpoint), out, splits=tuple(splits))
    return out


# ----------------------------------------------------------------------------
# Click displacement (targets generated on the fly from displaced points)
# ----------------------------------------------------------------------------
JIT = {"sigma": 0.0, "seed": 0, "radius": 25.0}
_manifest_cache = {}
_point_cache = {}


def _manifest():
    if "m" not in _manifest_cache:
        _manifest_cache["m"] = G.load_manifest()
    return _manifest_cache["m"]


def clean_points(sample_id: str) -> np.ndarray:
    """Expert points in padded (1406) coordinates, same convention as the tiles."""
    return G.read_gt_points(_manifest().loc[sample_id]["centroid_path"])


def displaced_points(sample_id: str) -> np.ndarray:
    """Fixed (per image, per sigma, per seed) random displacement of every click."""
    key = (sample_id, JIT["sigma"], JIT["seed"])
    if key not in _point_cache:
        rng = np.random.default_rng([int(JIT["seed"]), zlib.crc32(sample_id.encode())])
        _point_cache[key] = jitter_points(clean_points(sample_id), JIT["sigma"], rng)
    return _point_cache[key]


class JitteredTileDataset(G.PreparedTileDataset):
    """Same tiles/augmentation as the paper dataset, but offset targets are rebuilt
    from displaced clicks (module-level JIT config). sigma = 0 reproduces the paper
    targets up to the support-drawing details checked by `check_target_equivalence`."""

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image = cv2.imread(row.dic_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(row.dic_path)
        x0, y0 = int(row.x), int(row.y)
        pts = displaced_points(str(row.sample_id)) - np.asarray([x0, y0], np.float32)
        keep = ((pts[:, 0] >= -G.MAX_OFFSET) & (pts[:, 0] < TILE + G.MAX_OFFSET)
                & (pts[:, 1] >= -G.MAX_OFFSET) & (pts[:, 1] < TILE + G.MAX_OFFSET))
        offset, mask, valid, weights = make_targets(
            pts[keep], radius=JIT["radius"], max_offset=G.MAX_OFFSET, size=TILE)
        raw_image = np.ascontiguousarray(image, dtype=np.float32) / 255.
        neighbor_image = neighbor_row = None
        if self.with_neighbor:
            neighbor_row = self.rows.iloc[self.neighbor[index]]
            neighbor_image = cv2.imread(neighbor_row.dic_path, cv2.IMREAD_GRAYSCALE)
            if neighbor_image is None:
                raise FileNotFoundError(neighbor_row.dic_path)
            neighbor_image = np.ascontiguousarray(neighbor_image, dtype=np.float32) / 255.
        if self.augment:
            image, offset, mask, valid, weights = G.transform_training_tile(
                image, offset, mask, valid, weights)
        f = np.ascontiguousarray(image, dtype=np.float32) / 255.
        if self.augment and random.random() < .4:
            f = np.power(np.clip(f, 0, 1), random.uniform(.7, 1.5))
        if self.augment and random.random() < .4:
            f = np.clip(f * random.uniform(.8, 1.2) + random.uniform(-.1, .1), 0, 1)
        if self.augment and random.random() < .25:
            f = np.clip(f + np.random.normal(0, random.uniform(.005, .03), f.shape), 0, 1)
        item = {
            "image": torch.from_numpy(np.ascontiguousarray(f[None])).float(),
            "offset": torch.from_numpy(np.ascontiguousarray(offset)).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)),
            "valid": torch.from_numpy(np.ascontiguousarray(valid, dtype=np.float32)),
            "instance_weight": torch.from_numpy(np.ascontiguousarray(weights)).float(),
            "x": x0, "y": y0, "name": row.tile_name,
        }
        if self.with_neighbor:
            item.update({
                "raw_image": torch.from_numpy(np.ascontiguousarray(raw_image[None])).float(),
                "neighbor_image": torch.from_numpy(np.ascontiguousarray(neighbor_image[None])).float(),
                "neighbor_x": int(neighbor_row.x), "neighbor_y": int(neighbor_row.y)})
        return item


def check_target_equivalence(n_tiles: int = 8) -> pd.DataFrame:
    """Sanity check: with sigma = 0 the on-the-fly targets must match the stored paper targets."""
    JIT.update(sigma=0.0, seed=0, radius=25.0)
    ds = JitteredTileDataset(G.TILE_INDEX, "train", augment=False, with_neighbor=False)
    pick = np.linspace(0, len(ds) - 1, n_tiles, dtype=int)
    rows = []
    for i in pick:
        item = ds[int(i)]
        r = ds.rows.iloc[int(i)]
        stored_offset = np.load(r.offset_path)
        stored_mask = cv2.imread(r.region_path, cv2.IMREAD_GRAYSCALE) > 127
        new_mask = item["mask"].numpy()[0] > 0.5
        both = stored_mask & new_mask
        diff = (np.abs(item["offset"].numpy() - stored_offset)[:, both].max()
                if both.any() else np.nan)
        rows.append({"tile": r.tile_name,
                     "mask_iou": (stored_mask & new_mask).sum() / max((stored_mask | new_mask).sum(), 1),
                     "max_abs_offset_diff_px": diff})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print("Expect mask_iou ~ 1.0 and max_abs_offset_diff_px ~ 0 (or at most a few px at ties).")
    return out


# ----------------------------------------------------------------------------
# Summaries with animal-level bootstrap
# ----------------------------------------------------------------------------
def _stats(df: pd.DataFrame) -> dict:
    return {"MAPE": 100 * df["rel_err"].mean(), "bias": df["signed_err"].mean(),
            "F1_25": df["f1_25px"].mean(), "recall_25": df["recall_25px"].mean(),
            "precision_25": df["precision_25px"].mean()}


def cluster_ci(df: pd.DataFrame, B: int = 2000, seed: int = 0) -> dict:
    """95% interval from resampling ANIMALS (images of one animal are not independent)."""
    rng = np.random.default_rng(seed)
    animals = df["animal"].astype(str).unique()
    groups = {a: df[df["animal"].astype(str) == a] for a in animals}
    reps = []
    for _ in range(B):
        pick = rng.choice(animals, len(animals), replace=True)
        reps.append(_stats(pd.concat([groups[a] for a in pick], ignore_index=True)))
    reps = pd.DataFrame(reps)
    out = {f"{c}_lo": reps[c].quantile(.025) for c in reps}
    out.update({f"{c}_hi": reps[c].quantile(.975) for c in reps})
    return out


def summarize(df: pd.DataFrame, **labels) -> dict:
    s = _stats(df)
    s.update(cluster_ci(df))
    s.update({"images": len(df), "animals": df["animal"].nunique(), **labels})
    return s


def collect_arms(arms: dict) -> pd.DataFrame:
    """arms: {label: tag}. Reads results/<tag>/per_image_geocell_{filtered,unfiltered}.csv."""
    rows = []
    for label, tag in arms.items():
        for dec in ("filtered", "unfiltered"):
            p = RESULTS / tag / f"per_image_geocell_{dec}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df = df[df["split"] == "test"]
            rows.append(summarize(df, arm=label, tag=tag, decoder=dec))
    return pd.DataFrame(rows)


