"""
GeoCell for RGC images as an importable module: network, tiles, losses, training, inference,
decoding and evaluation (script form of the notebooks in this folder).

Data root: the GEOCELL_RGC_ROOT environment variable (default: the current folder).
"""
from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from torch.utils.data import DataLoader, Dataset

# --------------------------------------------------------------------------
# Paths, relative to GEOCELL_RGC_ROOT
# --------------------------------------------------------------------------
PROJECT = Path(os.environ.get("GEOCELL_RGC_ROOT", Path.cwd())).resolve()
RESULTS = PROJECT / "results"
RUNS = PROJECT / "experiments" / "runs"
MANIFEST_PATH = Path(os.environ.get("GEOCELL_RGC_MANIFEST",
                                    PROJECT / "RGC-Structured-Splits" / "rgc_structured_manifest.csv"))
TILE_INDEX = Path(os.environ.get("GEOCELL_RGC_TILE_INDEX", PROJECT / "RGC-Structured-Prepared" / "tile_index.csv"))
FROZEN_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "decoder.json"
BASELINE_INIT = RUNS / "rgc_approx_baseline" / "checkpoints" / "best.pt"

TILE_SIZE = 256
MAX_OFFSET = 50.0
PADDED_SIZE = 1406          # 1400 px images are zero-padded to 1406 for tiling
REGION_NAMES = {"C": "Central", "M": "Middle", "P": "Peripheral"}

BASIN_DESTINATION_TOLERANCE = 5.0
BASIN_PIXEL_STRIDE = 2
ADAPTIVE_REFERENCE_QUANTILE = 0.75


def tile_index_for_radius(radius: int) -> Path:
    """Radius 25 = the original tiles used by the paper model."""
    if int(radius) == 25:
        return TILE_INDEX
    return PROJECT / f"RGC-Structured-Prepared-R{int(radius)}" / "tile_index.csv"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Model (identical to the paper network; SwinUNETR feature size 48)
# --------------------------------------------------------------------------
def build_offset_model(feature_size: int = 48, max_offset: float = MAX_OFFSET,
                       out_channels: int = 2, use_checkpoint: bool = True):
    from monai.networks.nets import SwinUNETR  # imported lazily

    class OffsetFieldModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.max_offset = max_offset
            self.out_channels = out_channels
            self.backbone = SwinUNETR(
                spatial_dims=2, in_channels=1, out_channels=feature_size,
                feature_size=feature_size, depths=[2, 2, 2, 2],
                num_heads=[3, 6, 12, 24], use_checkpoint=use_checkpoint)
            self.refinement = nn.Sequential(
                nn.Conv2d(feature_size, feature_size, 3, padding=1, bias=False),
                nn.InstanceNorm2d(feature_size), nn.GELU(),
                nn.Conv2d(feature_size, feature_size, 3, padding=1, bias=False),
                nn.InstanceNorm2d(feature_size))
            self.offset_head = nn.Sequential(
                nn.Conv2d(feature_size, feature_size, 3, padding=1, bias=False),
                nn.InstanceNorm2d(feature_size), nn.GELU(),
                nn.Conv2d(feature_size, feature_size // 2, 3, padding=1, bias=False),
                nn.InstanceNorm2d(feature_size // 2), nn.GELU(),
                nn.Conv2d(feature_size // 2, out_channels, 1))

        def forward(self, image):
            features = self.backbone(image)
            features = features + self.refinement(features)
            out = self.offset_head(features)
            if self.out_channels == 2:
                return torch.tanh(out) * self.max_offset
            return out  # density baseline: raw map, activation applied by caller

    return OffsetFieldModel()


def load_state(model, checkpoint_path, device) -> dict:
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ck.get("model", ck.get("model_state_dict", ck if isinstance(ck, dict) else None))
    if state is None:
        raise KeyError(f"No model weights found in {checkpoint_path}")
    model.load_state_dict(state, strict=True)
    return ck


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------
class OriginalOffsetLoss(nn.Module):
    """Stage-1 loss (notebook 03A): offset, fixed-point, magnitude, background."""

    def __init__(self, weights: dict):
        super().__init__()
        self.w = weights

    def forward(self, pred, target, mask, valid=None, instance_weight=None):
        eps = 1e-6
        mask2 = mask.expand_as(pred)
        regression = (F.smooth_l1_loss(pred, target, reduction="none") * mask2).sum() / (mask2.sum() + eps)
        pred_mag = torch.linalg.vector_norm(pred, dim=1, keepdim=True)
        true_mag = torch.linalg.vector_norm(target, dim=1, keepdim=True)
        selected = true_mag[mask.bool()]
        positive_mean = (selected.mean().clamp_min(1.) if selected.numel()
                         else torch.ones((), device=pred.device))
        centre_weight = torch.exp(-true_mag / positive_mean) * mask
        fixed = (((pred_mag - true_mag) ** 2) * centre_weight).sum() / (centre_weight.sum() + eps)
        magnitude = (((pred_mag - true_mag) ** 2) * mask).sum() / (mask.sum() + eps)
        background = (pred.abs() * (1 - mask2)).sum() / ((1 - mask2).sum() + eps)
        total = (self.w["offset"] * regression + self.w["fixed"] * fixed
                 + self.w["magnitude"] * magnitude + self.w["background"] * background)
        return total, {"total": total.detach(), "offset": regression.detach(),
                       "fixed": fixed.detach(), "magnitude": magnitude.detach(),
                       "background": background.detach()}


def bilinear_vote(offset, strength=None, temperature=1.0):
    """Differentiable bilinear splatting with FP32 accumulation (notebook 03C)."""
    work = offset.float()
    b, _, h, w = work.shape
    dtype = torch.float32
    device = work.device
    yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                            torch.arange(w, device=device, dtype=dtype), indexing="ij")
    xx = xx[None].expand(b, -1, -1)
    yy = yy[None].expand(b, -1, -1)
    tx = xx + work[:, 0]
    ty = yy + work[:, 1]
    x0 = torch.floor(tx)
    y0 = torch.floor(ty)
    fx = tx - x0
    fy = ty - y0
    if strength is None:
        magnitude = torch.linalg.vector_norm(work, dim=1)
        strength = torch.sigmoid((magnitude - 1.0) / temperature)
    else:
        strength = strength[:, 0].float()
    vote = torch.zeros(b * h * w, device=device, dtype=dtype)
    batch_base = torch.arange(b, device=device)[:, None, None] * (h * w)
    for ox, oy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi = x0.long() + ox
        yi = y0.long() + oy
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        flat = batch_base + yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)
        vote.scatter_add_(0, flat.reshape(-1), (strength * weight * inside).reshape(-1))
    return vote.reshape(b, 1, h, w)


def overlap_consistency(pred_a, pred_b, xa, ya, xb, yb, tile_size=TILE_SIZE):
    losses = []
    for i in range(len(pred_a)):
        ax, ay, bx, by = int(xa[i]), int(ya[i]), int(xb[i]), int(yb[i])
        gx0, gy0 = max(ax, bx), max(ay, by)
        gx1, gy1 = min(ax + tile_size, bx + tile_size), min(ay + tile_size, by + tile_size)
        if gx1 <= gx0 or gy1 <= gy0:
            continue
        a = pred_a[i, :, gy0 - ay:gy1 - ay, gx0 - ax:gx1 - ax]
        b = pred_b[i, :, gy0 - by:gy1 - by, gx0 - bx:gx1 - bx]
        losses.append(F.smooth_l1_loss(a, b))
    return torch.stack(losses).mean() if losses else pred_a.sum() * 0.


DEFAULT_REG_CFG = {
    "loss_weights": {"offset": 1.0, "fixed": 2.0, "magnitude": 1.0, "background": 0.5,
                     "hard_background": 0.25, "sink_positive": 0.15,
                     "sink_negative": 0.20, "overlap": 0.10},
    "hard_background_fraction": 0.02, "background_guard_radius": 5,
    "sink_radius": 8, "sink_vote_temperature": 1.0, "overlap_every_batches": 4,
}

ABLATION_VARIANTS = {          # which loss weights are set to 0
    "full": [],
    "no_sink": ["sink_positive", "sink_negative"],
    "no_hardbg": ["hard_background"],
    "no_sink_no_hardbg": ["sink_positive", "sink_negative", "hard_background"],
    "no_overlap": ["overlap"],
    "none": ["sink_positive", "sink_negative", "hard_background", "overlap"],
}


class SinkRegularizedLoss(nn.Module):
    """Stage-2 loss (notebook 03C). Terms with weight 0 are skipped entirely."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.w = cfg["loss_weights"]

    def forward(self, pred, target, mask, valid=None, instance_weight=None):
        eps = 1e-6
        w = self.w
        mask2 = mask.expand_as(pred)
        regression = (F.smooth_l1_loss(pred, target, reduction="none") * mask2).sum() / (mask2.sum() + eps)
        pred_mag = torch.linalg.vector_norm(pred, dim=1, keepdim=True)
        true_mag = torch.linalg.vector_norm(target, dim=1, keepdim=True)
        selected = true_mag[mask.bool()]
        positive_mean = (selected.mean().clamp_min(1.) if selected.numel()
                         else torch.ones((), device=pred.device))
        centre_weight = torch.exp(-true_mag / positive_mean) * mask
        fixed = (((pred_mag - true_mag) ** 2) * centre_weight).sum() / (centre_weight.sum() + eps)
        magnitude = (((pred_mag - true_mag) ** 2) * mask).sum() / (mask.sum() + eps)
        background_mask = 1 - mask
        background = (pred_mag * background_mask).sum() / (background_mask.sum() + eps)

        zero = pred.sum() * 0.
        hard_background = zero
        if w["hard_background"] > 0:
            guard = 2 * self.cfg["background_guard_radius"] + 1
            dilated = F.max_pool2d(mask, kernel_size=guard, stride=1, padding=guard // 2)
            safe = (1 - dilated).bool()
            values = pred_mag[safe]
            if values.numel():
                k = max(1, int(self.cfg["hard_background_fraction"] * values.numel()))
                hard_background = torch.topk(values, k=min(k, values.numel())).values.mean()

        sink_positive = zero
        sink_negative = zero
        if w["sink_positive"] > 0 or w["sink_negative"] > 0:
            pred_vote = bilinear_vote(pred, temperature=self.cfg["sink_vote_temperature"])
            with torch.no_grad():
                target_vote = bilinear_vote(target, strength=mask)
                radius = self.cfg["sink_radius"]
                pooled = F.max_pool2d(target_vote, kernel_size=2 * radius + 1, stride=1, padding=radius)
                target_peak = ((target_vote >= pooled - 1e-6) & (target_vote > 1.0)).float()
                protected = F.max_pool2d(target_peak, kernel_size=2 * radius + 1, stride=1, padding=radius)
            vote_scale = pred_vote.amax(dim=(2, 3), keepdim=True).clamp_min(eps)
            pred_vote_n = pred_vote / vote_scale
            local_peak = F.max_pool2d(pred_vote_n, kernel_size=2 * radius + 1, stride=1, padding=radius)
            sink_positive = ((1 - local_peak) * target_peak).sum() / (target_peak.sum() + eps)
            unsupported = pred_vote_n[(protected < 0.5)]
            if unsupported.numel():
                k = max(1, int(self.cfg["hard_background_fraction"] * unsupported.numel()))
                sink_negative = torch.topk(unsupported, k=min(k, unsupported.numel())).values.mean()

        total = (w["offset"] * regression + w["fixed"] * fixed + w["magnitude"] * magnitude
                 + w["background"] * background + w["hard_background"] * hard_background
                 + w["sink_positive"] * sink_positive + w["sink_negative"] * sink_negative)
        # "core" = the four terms every variant keeps; used for fair checkpoint selection.
        core = (w["offset"] * regression + w["fixed"] * fixed + w["magnitude"] * magnitude
                + w["background"] * background)
        return total, {"total": total.detach(), "core": core.detach(),
                       "offset": regression.detach(), "fixed": fixed.detach(),
                       "magnitude": magnitude.detach(), "background": background.detach(),
                       "hard_background": hard_background.detach(),
                       "sink_positive": sink_positive.detach(),
                       "sink_negative": sink_negative.detach()}


# --------------------------------------------------------------------------
# Training data
# --------------------------------------------------------------------------
def transform_training_tile(image, offset, mask, valid, weights):
    if random.random() < .5:
        image = np.fliplr(image); offset = np.flip(offset, axis=2); offset[0] *= -1
        mask = np.flip(mask, axis=2); valid = np.flip(valid, axis=2); weights = np.flip(weights, axis=2)
    if random.random() < .5:
        image = np.flipud(image); offset = np.flip(offset, axis=1); offset[1] *= -1
        mask = np.flip(mask, axis=1); valid = np.flip(valid, axis=1); weights = np.flip(weights, axis=1)
    k = random.randrange(4)
    for _ in range(k):
        image = np.rot90(image, 1); offset = np.rot90(offset, 1, axes=(1, 2))
        old_dx = offset[0].copy(); old_dy = offset[1].copy()
        offset[0] = -old_dy; offset[1] = old_dx
        mask = np.rot90(mask, 1, axes=(1, 2)); valid = np.rot90(valid, 1, axes=(1, 2))
        weights = np.rot90(weights, 1, axes=(1, 2))
    return image, offset, mask, valid, weights


class PreparedTileDataset(Dataset):
    """Prepared RGC tiles (any radius). with_neighbor=True adds the overlap pair."""

    def __init__(self, index_csv, split, augment=False, with_neighbor=False):
        index = pd.read_csv(index_csv)
        self.rows = index[index.split == split].reset_index(drop=True)
        self.augment = augment
        self.with_neighbor = with_neighbor
        required = {"dic_path", "region_path", "valid_path", "offset_path", "weight_path"}
        missing = required - set(self.rows.columns)
        if missing:
            raise ValueError(f"Prepared index missing columns {missing}: {index_csv}")
        if self.rows.empty:
            raise ValueError(f"No prepared tiles for split '{split}' in {index_csv}")
        self.neighbor = []
        if with_neighbor:
            lookup = {(str(r.sample_id), int(r.x), int(r.y)): i for i, r in self.rows.iterrows()}
            step = 230
            for _, r in self.rows.iterrows():
                key, x, y = str(r.sample_id), int(r.x), int(r.y)
                found = next((lookup[(key, nx, ny)] for nx, ny in
                              ((x + step, y), (x, y + step), (x - step, y), (x, y - step))
                              if (key, nx, ny) in lookup), None)
                if found is None:
                    raise ValueError(f"No overlapping neighbour for {r.tile_name}")
                self.neighbor.append(found)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image = cv2.imread(row.dic_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(row.region_path, cv2.IMREAD_GRAYSCALE)
        valid = cv2.imread(row.valid_path, cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or valid is None:
            raise FileNotFoundError(f"Missing prepared image for {row.tile_name}")
        offset = np.load(row.offset_path).astype(np.float32, copy=False)
        weights = np.load(row.weight_path).astype(np.float32, copy=False)
        mask = (mask > 127).astype(np.uint8)[None]
        valid = (valid > 127).astype(np.uint8)[None]
        raw_image = np.ascontiguousarray(image, dtype=np.float32) / 255.
        neighbor_image = None
        neighbor_row = None
        if self.with_neighbor:
            neighbor_row = self.rows.iloc[self.neighbor[index]]
            neighbor_image = cv2.imread(neighbor_row.dic_path, cv2.IMREAD_GRAYSCALE)
            if neighbor_image is None:
                raise FileNotFoundError(neighbor_row.dic_path)
            neighbor_image = np.ascontiguousarray(neighbor_image, dtype=np.float32) / 255.
        if self.augment:
            image, offset, mask, valid, weights = transform_training_tile(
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
            "x": int(row.x), "y": int(row.y), "name": row.tile_name,
        }
        if self.with_neighbor:
            item.update({
                "raw_image": torch.from_numpy(np.ascontiguousarray(raw_image[None])).float(),
                "neighbor_image": torch.from_numpy(np.ascontiguousarray(neighbor_image[None])).float(),
                "neighbor_x": int(neighbor_row.x), "neighbor_y": int(neighbor_row.y)})
        return item


# --------------------------------------------------------------------------
# Training loop (stage 1 = 03A, stage 2 = 03C)
# --------------------------------------------------------------------------
STAGE_DEFAULTS = {
    1: dict(lr=1e-5, min_lr=1e-6, tmax=20, stop_after=7, patience=6),
    2: dict(lr=5e-6, min_lr=5e-7, tmax=12, stop_after=9, patience=5),
}


def run_epoch(model, loader, criterion, device, stage, optimizer=None, scaler=None,
              overlap_weight=0.0, overlap_every=4, amp=True):
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    n = 0
    for bi, b in enumerate(loader, 1):
        image = b["image"].to(device, non_blocking=True)
        target = b["offset"].to(device, non_blocking=True)
        mask = b["mask"].to(device, non_blocking=True)
        valid = b["valid"].to(device, non_blocking=True)
        iw = b["instance_weight"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(
                device_type=device.type, enabled=amp and device.type == "cuda"):
            pred = model(image)
            base_loss, stats = criterion(pred, target, mask, valid, iw)
            overlap = pred.sum() * 0.
            if training and stage == 2 and overlap_weight > 0 and bi % overlap_every == 0:
                raw = b["raw_image"].to(device, non_blocking=True)
                nb = b["neighbor_image"].to(device, non_blocking=True)
                pair = model(torch.cat([raw, nb], dim=0))
                pa, pb = pair.chunk(2, dim=0)
                overlap = overlap_consistency(pa, pb, b["x"], b["y"], b["neighbor_x"], b["neighbor_y"])
            loss = base_loss + overlap_weight * overlap
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
        cur = {k: float(v) for k, v in stats.items()}
        cur["total"] = float(loss.detach())
        cur["overlap"] = float(overlap.detach())
        for k, v in cur.items():
            totals[k] = totals.get(k, 0.) + v
        n += 1
        if bi == 1 or bi % 100 == 0 or bi == len(loader):
            print(("train" if training else "val"), f"{bi}/{len(loader)}",
                  f"loss={cur['total']:.5f}", flush=True)
    return {k: v / max(n, 1) for k, v in totals.items()}


def train_stage(*, stage: int, tile_index, init_checkpoint, out_dir, seed: int,
                loss_weights: dict | None = None, stop_after: int | None = None,
                lr: float | None = None, min_lr: float | None = None,
                tmax: int | None = None, patience: int | None = None,
                batch_size: int = 4, num_workers: int = 0, amp: bool = True,
                device=None) -> Path:
    """Train one stage. Returns the checkpoint directory. Resumable via last.pt."""
    device = device or get_device()
    d = STAGE_DEFAULTS[stage]
    lr = lr if lr is not None else d["lr"]
    min_lr = min_lr if min_lr is not None else d["min_lr"]
    tmax = tmax if tmax is not None else d["tmax"]
    stop_after = stop_after if stop_after is not None else d["stop_after"]
    patience = patience if patience is not None else d["patience"]
    out_dir = Path(out_dir)
    ckdir = out_dir / "checkpoints"
    ckdir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    if stage == 1:
        weights = {"offset": 1.0, "fixed": 2.0, "magnitude": 1.0, "background": 0.5}
        weights.update(loss_weights or {})
        criterion = OriginalOffsetLoss(weights)
        overlap_weight, overlap_every = 0.0, 4
        reg_cfg = {"loss_weights": weights}
    else:
        reg_cfg = json.loads(json.dumps(DEFAULT_REG_CFG))
        reg_cfg["loss_weights"].update(loss_weights or {})
        criterion = SinkRegularizedLoss(reg_cfg)
        overlap_weight = reg_cfg["loss_weights"]["overlap"]
        overlap_every = reg_cfg["overlap_every_batches"]

    train_ds = PreparedTileDataset(tile_index, "train", True, with_neighbor=(stage == 2 and overlap_weight > 0))
    val_ds = PreparedTileDataset(tile_index, "validation", False, with_neighbor=False)
    args = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, shuffle=True, **args)
    val_loader = DataLoader(val_ds, shuffle=False, **args)

    model = build_offset_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tmax, eta_min=min_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")

    start, best_total, best_core, stale = 1, float("inf"), float("inf"), 0
    last = ckdir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start = ck["epoch"] + 1
        best_total = ck.get("best_val_loss", best_total)
        best_core = ck.get("best_val_core", best_core)
        stale = ck.get("stale", 0)
        print("Resumed", last, "at epoch", start, flush=True)
    else:
        load_state(model, init_checkpoint, device)
        print("Initialised from", init_checkpoint, flush=True)
    if start > stop_after:
        print("Stage already finished.", flush=True)
        return ckdir

    metrics_path = out_dir / "training_metrics.csv"
    cols = None
    for epoch in range(start, min(tmax, stop_after) + 1):
        t0 = time.time()
        print(f"\n===== stage {stage} epoch {epoch} | lr={optimizer.param_groups[0]['lr']:.8f} =====", flush=True)
        tr = run_epoch(model, train_loader, criterion, device, stage, optimizer, scaler,
                       overlap_weight, overlap_every, amp)
        va = run_epoch(model, val_loader, criterion, device, stage, None, None, 0.0, 4, amp)
        # val total must not include the overlap term (it is not computed in validation)
        va_total = va["total"]
        va_core = va.get("core", va["total"])
        improved = va_total < best_total
        if improved:
            best_total, stale = va_total, 0
        else:
            stale += 1
        improved_core = va_core < best_core
        if improved_core:
            best_core = va_core
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "minutes": (time.time() - t0) / 60}
        row.update({f"train_{k}": v for k, v in tr.items()})
        row.update({f"val_{k}": v for k, v in va.items()})
        if cols is None:
            cols = list(row.keys())
        new_file = not metrics_path.exists()
        with metrics_path.open("a", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            if new_file:
                wr.writeheader()
            wr.writerow(row)
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "best_val_loss": best_total,
                 "best_val_core": best_core, "stale": stale, "seed": seed, "stage": stage,
                 "config": reg_cfg}
        torch.save(state, last)
        if improved:
            torch.save(state, ckdir / "best_loss.pt")
        if improved_core:
            torch.save(state, ckdir / "best_core.pt")
        scheduler.step()
        print(f"epoch={epoch} train={tr['total']:.5f} val={va_total:.5f} best={best_total:.5f} "
              f"min={row['minutes']:.1f}", flush=True)
        if stale >= patience:
            print("Early stopping.", flush=True)
            break
    return ckdir


# --------------------------------------------------------------------------
# Full-image inference and the frozen GeoCell decoder (notebook 09)
# --------------------------------------------------------------------------
def load_manifest() -> pd.DataFrame:
    m = pd.read_csv(MANIFEST_PATH)
    m["sample_id"] = m["sample_id"].astype(str)
    return m.set_index("sample_id", drop=False)


def load_frozen_config(path=None) -> dict:
    cfg = json.loads(Path(path or FROZEN_CONFIG_PATH).read_text(encoding="utf-8-sig"))
    return cfg


def read_gt_points(centroid_path) -> np.ndarray:
    """Points in PADDED (1406) coordinates, as used by notebook 09."""
    gt = cv2.imread(str(centroid_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(centroid_path)
    h, w = gt.shape
    n, labels, stats, centres = cv2.connectedComponentsWithStats((gt > 20).astype(np.uint8), 8)
    pad_left = (PADDED_SIZE - w) // 2
    pad_top = (PADDED_SIZE - h) // 2
    pts = np.asarray(centres[1:], np.float32).reshape(-1, 2)
    return pts + np.asarray([pad_left, pad_top], np.float32)


def sample_rows(tile_index: pd.DataFrame, sample_id: str) -> pd.DataFrame:
    return tile_index[tile_index["sample_id"] == sample_id].sort_values(["y", "x"])


def blend_window(size=TILE_SIZE) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    edge = np.minimum.reduce([xx + 1, yy + 1, size - xx, size - yy]).astype(np.float32)
    return np.maximum(edge, 1.)


def reconstruct_dic(rows: pd.DataFrame) -> np.ndarray:
    height = int((rows["y"] + TILE_SIZE).max())
    width = int((rows["x"] + TILE_SIZE).max())
    total = np.zeros((height, width), np.float32)
    weights = np.zeros((height, width), np.float32)
    window = blend_window()
    for row in rows.itertuples(index=False):
        tile = cv2.imread(row.dic_path, cv2.IMREAD_GRAYSCALE)
        if tile is None:
            raise FileNotFoundError(row.dic_path)
        total[row.y:row.y + TILE_SIZE, row.x:row.x + TILE_SIZE] += tile * window
        weights[row.y:row.y + TILE_SIZE, row.x:row.x + TILE_SIZE] += window
    return np.clip(total / np.maximum(weights, 1e-6), 0, 255).astype(np.uint8)


@torch.inference_mode()
def predict_full(model, rows: pd.DataFrame, device, batch_tiles=4, channels=2) -> np.ndarray:
    height = int((rows["y"] + TILE_SIZE).max())
    width = int((rows["x"] + TILE_SIZE).max())
    total = np.zeros((channels, height, width), np.float32)
    weights = np.zeros((height, width), np.float32)
    window = blend_window()
    records = list(rows.itertuples(index=False))
    for start in range(0, len(records), batch_tiles):
        group = records[start:start + batch_tiles]
        images = []
        for row in group:
            tile = cv2.imread(row.dic_path, cv2.IMREAD_GRAYSCALE)
            if tile is None:
                raise FileNotFoundError(row.dic_path)
            images.append(tile.astype(np.float32) / 255.)
        batch = torch.from_numpy(np.stack(images)[:, None]).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            preds = model(batch).float().cpu().numpy()
        for pred, row in zip(preds, group):
            total[:, row.y:row.y + TILE_SIZE, row.x:row.x + TILE_SIZE] += pred * window
            weights[row.y:row.y + TILE_SIZE, row.x:row.x + TILE_SIZE] += window
    return total / np.maximum(weights[None], 1e-6)


def merge_overlapping(centroids, radius=15):
    centroids = np.asarray(centroids, dtype=float).reshape(-1, 2)
    visited = np.zeros(len(centroids), dtype=bool)
    merged = []
    for i in range(len(centroids)):
        if visited[i]:
            continue
        cluster = [centroids[i]]
        visited[i] = True
        for j in range(i + 1, len(centroids)):
            if visited[j]:
                continue
            if np.linalg.norm(centroids[i] - centroids[j]) < 2 * radius:
                cluster.append(centroids[j])
                visited[j] = True
        merged.append(tuple(cluster[0]) if len(cluster) == 1 else tuple(np.mean(cluster, axis=0)))
    return np.asarray(merged, np.float32).reshape(-1, 2)


def decode(offset, decoder: dict):
    dx, dy = offset
    height, width = dx.shape
    magnitude = np.sqrt(dx ** 2 + dy ** 2 + 1e-8)
    dxn, dyn = dx / magnitude, dy / magnitude
    coherence = np.sqrt(uniform_filter(dxn, size=7) ** 2 + uniform_filter(dyn, size=7) ** 2)
    yy, xx = np.mgrid[:height, :width]
    valid = (magnitude > .5) & (magnitude < magnitude.max() * .95) & (coherence > 0)
    tx = (xx + dx)[valid]
    ty = (yy + dy)[valid]
    inside = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height)
    vote = np.zeros((height, width), np.float32)
    np.add.at(vote, (np.clip(ty[inside].astype(int), 0, height - 1),
                     np.clip(tx[inside].astype(int), 0, width - 1)), 1)
    smooth = gaussian_filter(vote, decoder["gaussian_sigma"])
    threshold = smooth.mean() + decoder["threshold_std_factor"] * smooth.std()
    rc = peak_local_max(smooth, min_distance=decoder["minimum_peak_distance"],
                        threshold_abs=threshold, exclude_border=False, num_peaks=2000)
    raw = np.asarray([(int(c), int(r)) for r, c in rc], np.float32).reshape(-1, 2)
    return merge_overlapping(raw, radius=decoder["merge_radius"]), vote, smooth, len(raw)


def offset_basin_radii(offset, centroids, pixel_stride=BASIN_PIXEL_STRIDE,
                       tolerance=BASIN_DESTINATION_TOLERANCE) -> np.ndarray:
    """q90 of offset magnitudes assigned to each centroid (notebook 09, cell 6)."""
    centroids = np.asarray(centroids, np.float32).reshape(-1, 2)
    if not len(centroids):
        return np.zeros(0, float)
    dx, dy = offset
    height, width = dx.shape
    xs = np.arange(0, width, pixel_stride)
    ys = np.arange(0, height, pixel_stride)
    gx, gy = np.meshgrid(xs, ys)
    sdx, sdy = dx[::pixel_stride, ::pixel_stride], dy[::pixel_stride, ::pixel_stride]
    magnitude = np.hypot(sdx, sdy)
    full_mag = np.hypot(dx, dy) + 1e-8
    coh = np.sqrt(uniform_filter(dx / full_mag, size=7) ** 2 + uniform_filter(dy / full_mag, size=7) ** 2)
    valid = (magnitude > .5) & (magnitude < full_mag.max() * .95) & (coh[::pixel_stride, ::pixel_stride] > 0)
    dest = np.column_stack([(gx + sdx)[valid], (gy + sdy)[valid]])
    mags = magnitude[valid]
    tree = cKDTree(centroids)
    dist, owner = tree.query(dest, k=1, distance_upper_bound=tolerance, workers=-1)
    assigned = np.isfinite(dist) & (owner < len(centroids))
    owner, mags = owner[assigned], mags[assigned]
    radii = np.zeros(len(centroids), float)
    for i in range(len(centroids)):
        sel = mags[owner == i]
        radii[i] = float(np.quantile(sel, .90)) if len(sel) else 0.0
    return radii


def crowding_threshold(radii, pred, frozen: dict) -> dict:
    positive = radii[np.isfinite(radii) & (radii > 0)]
    ref = float(np.quantile(positive, ADAPTIVE_REFERENCE_QUANTILE)) if len(positive) else 0.0
    if len(pred) > 1:
        nearest = cKDTree(pred).query(pred, k=2, workers=-1)[0][:, 1]
        median_nn = float(np.median(nearest[np.isfinite(nearest)]))
    else:
        median_nn = float("inf")
    spacing = median_nn / max(2 * ref, 1e-6) if np.isfinite(median_nn) else float("inf")
    g = float(frozen["frozen_global_spacing_reference"])
    excess = max(0.0, (g - spacing) / max(g, 1e-6)) if np.isfinite(spacing) else 0.0
    mult = max(float(frozen["minimum_crowding_multiplier"]),
               1.0 - float(frozen["selected_crowding_strength"]) * excess)
    return {"image_reference_radius_q75": ref, "median_predicted_nn_distance": median_nn,
            "spacing_ratio": spacing, "crowding_excess": excess, "crowding_multiplier": mult,
            "adaptive_minimum_radius": float(frozen["selected_base_ratio"]) * ref * mult}


# --------------------------------------------------------------------------
# Metrics and the common per-image schema
# --------------------------------------------------------------------------
def localization_metrics(gt, pred, radius):
    """One-to-one point matching: first the MOST pairs within `radius`, then the smallest total distance.

    Pairs farther apart than `radius` get one large constant cost, so they can never pull the
    assignment away from a valid pair.
    """
    gt = np.asarray(gt, np.float32).reshape(-1, 2)
    pred = np.asarray(pred, np.float32).reshape(-1, 2)
    if len(gt) and len(pred):
        dist = np.linalg.norm(gt[:, None] - pred[None], axis=2)
        r, c = linear_sum_assignment(np.where(dist <= radius, dist, 1e6))
        tp = int((dist[r, c] <= radius).sum())
    else:
        tp = 0
    fp, fn = len(pred) - tp, len(gt) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {f"tp_{radius}px": tp, f"fp_{radius}px": fp, f"fn_{radius}px": fn,
            f"precision_{radius}px": precision, f"recall_{radius}px": recall,
            f"f1_{radius}px": f1, f"jaccard_{radius}px": tp / max(tp + fp + fn, 1)}


def common_row(split, sample_id, info, gt_points, pred_points, pred_count=None) -> dict:
    """One row of the shared schema used by every method (see stats script)."""
    pred_points = np.asarray(pred_points, np.float32).reshape(-1, 2)
    n_pred = float(len(pred_points) if pred_count is None else pred_count)
    n_gt = len(gt_points)
    row = {"split": split, "sample_id": sample_id, "animal": str(info["animal"]),
           "region": REGION_NAMES.get(info["region"], info["region"]),
           "gt_count": n_gt, "pred_count": n_pred,
           "signed_err": n_pred - n_gt, "abs_err": abs(n_pred - n_gt),
           "rel_err": abs(n_pred - n_gt) / max(n_gt, 1)}
    for radius in (15, 20, 25, 30):
        row.update(localization_metrics(gt_points, pred_points, radius))
    return row


def summarize_common(df: pd.DataFrame, by=("split",)) -> pd.DataFrame:
    g = df.groupby(list(by))
    out = g.agg(images=("sample_id", "count"), MAE=("abs_err", "mean"),
                MAPE=("rel_err", "mean"), bias=("signed_err", "mean"),
                f1_25px=("f1_25px", "mean"), precision_25px=("precision_25px", "mean"),
                recall_25px=("recall_25px", "mean")).reset_index()
    out["MAPE"] = 100 * out["MAPE"]
    return out


def evaluate_geocell_checkpoint(checkpoint_path, out_dir, splits=("validation", "test"),
                                tile_index_csv=TILE_INDEX, frozen=None, device=None,
                                tag="geocell") -> dict:
    """Frozen-decoder evaluation (paper protocol). Writes per-image CSVs.

    Always evaluates on the ORIGINAL V2 DIC tiles (independent of training radius).
    Writes <out_dir>/per_image_<tag>_filtered.csv and ..._unfiltered.csv.
    """
    device = device or get_device()
    frozen = frozen or load_frozen_config()
    decoder = frozen["decoder"]
    manifest = load_manifest()
    index = pd.read_csv(tile_index_csv)
    index["sample_id"] = index["sample_id"].astype(str)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_offset_model().to(device)
    ck = load_state(model, checkpoint_path, device)
    model.eval()
    rows_f, rows_u, points = [], [], {}
    for split in splits:
        ids = sorted(index.loc[index["split"] == split, "sample_id"].unique())
        for k, sid in enumerate(ids, 1):
            info = manifest.loc[sid]
            gt = read_gt_points(info["centroid_path"])
            offset = predict_full(model, sample_rows(index, sid), device)
            pred, _, _, _ = decode(offset, decoder)
            radii = offset_basin_radii(offset, pred)
            geom = crowding_threshold(radii, pred, frozen)
            keep = radii >= geom["adaptive_minimum_radius"]
            final = pred[keep]
            rf = common_row(split, sid, info, gt, final)
            rf.update({"spacing_ratio": geom["spacing_ratio"], "crowding_excess": geom["crowding_excess"]})
            ru = common_row(split, sid, info, gt, pred)
            rows_f.append(rf)
            rows_u.append(ru)
            points[f"{split}/{sid}"] = {"filtered": final.round(1).tolist(), "unfiltered": pred.round(1).tolist()}
            if k % 20 == 0:
                print(f"  {split}: {k}/{len(ids)}", flush=True)
    df_f, df_u = pd.DataFrame(rows_f), pd.DataFrame(rows_u)
    df_f.to_csv(out_dir / f"per_image_{tag}_filtered.csv", index=False)
    df_u.to_csv(out_dir / f"per_image_{tag}_unfiltered.csv", index=False)
    (out_dir / f"points_{tag}.json").write_text(json.dumps(points), encoding="utf-8")
    summ_f = summarize_common(df_f).assign(decoder="filtered")
    summ_u = summarize_common(df_u).assign(decoder="unfiltered")
    summary = pd.concat([summ_f, summ_u])
    summary.to_csv(out_dir / f"summary_{tag}.csv", index=False)
    reg = pd.concat([summarize_common(df_f, ("split", "region")).assign(decoder="filtered")])
    reg.to_csv(out_dir / f"summary_{tag}_by_region.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    return {"checkpoint": str(checkpoint_path), "epoch": ck.get("epoch"),
            "summary": summary.to_dict("records")}


# --------------------------------------------------------------------------
# Tiled inference on an image of any size (at least one tile)
# --------------------------------------------------------------------------
def _positions(n: int, stride: int = 230):
    pos = list(range(0, max(n - TILE_SIZE, 0) + 1, stride))
    if pos[-1] + TILE_SIZE < n:
        pos.append(n - TILE_SIZE)
    return pos


@torch.inference_mode()
def predict_array(model, image_u8: np.ndarray, device, stride=230, batch_tiles=4) -> np.ndarray:
    """Tiled prediction with the same edge-distance blending as the paper (any image size >= 256)."""
    h, w = image_u8.shape
    coords = [(x, y) for y in _positions(h, stride) for x in _positions(w, stride)]
    total = np.zeros((2, h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    win = blend_window()
    for s in range(0, len(coords), batch_tiles):
        group = coords[s:s + batch_tiles]
        batch = np.stack([image_u8[y:y + TILE_SIZE, x:x + TILE_SIZE].astype(np.float32) / 255.
                          for x, y in group])[:, None]
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            preds = model(torch.from_numpy(batch).to(device)).float().cpu().numpy()
        for p, (x, y) in zip(preds, group):
            total[:, y:y + TILE_SIZE, x:x + TILE_SIZE] += p * win
            wsum[y:y + TILE_SIZE, x:x + TILE_SIZE] += win
    return total / np.maximum(wsum[None], 1e-6)
