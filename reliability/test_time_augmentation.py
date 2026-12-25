"""
Comparison baseline for per-cell reliability: test-time augmentation (TTA). Inference only.

The image is shown to the SAME model 8 times (4 rotations, each with and without a mirror).
A detection that reappears in most views is trusted; one that does not is doubtful.
The detections being scored are exactly the ones saved by run_rgc.py / run_dsb.py, so the comparison is like for like:
  field geometry (ours)  : 1 forward pass
  TTA                    : 8 forward passes
Every choice for TTA (matching radius, logistic fit) is made on validation.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import features as C

VIEWS = [(k, mirror) for mirror in (False, True) for k in range(4)]      # VIEWS[0] is the identity
OURS = "field geometry (ours, 1 pass)"
RAW = "TTA agreement, no fitting (8 passes)"
FITTED = "TTA + logistic fit (8 passes)"
BOTH = "field geometry + TTA (8 passes)"
PEAK = "vote peak only (1 pass)"
TTA_NAMES = ["tta_hits", "tta_dist", "tta_peak", "peak_rel"]
FEATURES = {PEAK: C.SETS["vote peak only"], OURS: C.SETS["field geometry"],
            FITTED: TTA_NAMES, BOTH: C.SETS["field geometry"] + TTA_NAMES[:3]}


# ----------------------------------------------------------------------------
# Views
# ----------------------------------------------------------------------------
def transform(a, k, mirror):
    a = np.fliplr(a) if mirror else a
    return np.ascontiguousarray(np.rot90(a, k))


def to_original(points, shape, k, mirror) -> np.ndarray:
    """(x, y) found in a transformed image -> (x, y) in the original image (exact, the map is affine)."""
    points = np.asarray(points, np.float32).reshape(-1, 2)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    out = np.empty_like(points)
    for i, grid in enumerate((xx, yy)):
        g = transform(grid, k, mirror)
        origin = float(g[0, 0])
        out[:, i] = origin + points[:, 0] * (g[0, 1] - origin) + points[:, 1] * (g[1, 0] - origin)
    return out


def view_detections(image, forward, decode, path) -> list:
    """Detections of all 8 views of one image as arrays (x, y, relative peak). Cached per image."""
    path = Path(path)
    if path.exists():
        z = np.load(path)
        return [z[f"v{i}"] for i in range(len(VIEWS))]
    out = []
    for k, mirror in VIEWS:
        img = transform(image, k, mirror)
        pred, smooth = decode(forward(img))
        pred = np.asarray(pred, np.float32).reshape(-1, 2)
        peaks = maximum_filter(smooth, size=5)
        px = np.clip(np.rint(pred[:, 0]).astype(int), 0, img.shape[1] - 1)
        py = np.clip(np.rint(pred[:, 1]).astype(int), 0, img.shape[0] - 1)
        peak = peaks[py, px].astype(np.float32)
        if len(peak):
            peak = peak / max(float(np.median(peak)), 1e-6)
        out.append(np.column_stack([to_original(pred, image.shape, k, mirror), peak]).astype(np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"v{i}": v for i, v in enumerate(out)})
    return out


def collect_views(det, cache_dir, load_image, forward, decode, label="") -> dict:
    """Run the 8 views for every image in `det`; check that the identity view reproduces `det`."""
    views, agreement = {}, []
    ids = sorted(det["sample_id"].astype(str).unique())
    t0 = time.time()
    for n, sid in enumerate(ids, 1):
        v = view_detections(load_image(sid), forward, decode, Path(cache_dir) / f"{sid}.npz")
        saved = det.loc[det["sample_id"].astype(str) == sid, ["x", "y"]].to_numpy(np.float32)
        now = v[0][:, :2]
        same = 0.0
        if len(now) and len(saved):
            same = float((cdist(saved, now).min(1) <= 1.5).mean()) * min(len(saved), len(now)) / max(len(saved), len(now))
        agreement.append(same)
        if n == 1 and same < 0.95:
            raise RuntimeError(f"Identity view does not reproduce the saved detections of {sid} "
                               f"(agreement {same:.2f}, {len(saved)} saved, {len(now)} now). "
                               "Stop and send me this message.")
        views[sid] = v
        if n % 20 == 0 or n == len(ids):
            print(f"{label}: {n}/{len(ids)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"{label}: identity view reproduces the saved detections: "
          f"mean {np.mean(agreement):.3f}, worst {np.min(agreement):.3f}")
    return views


# ----------------------------------------------------------------------------
# TTA features of each saved detection
# ----------------------------------------------------------------------------
def add_tta_features(det, views, radius) -> pd.DataFrame:
    det = det.reset_index(drop=True).copy()
    hits, dist, peak = np.ones(len(det)), np.zeros(len(det)), det["peak_rel"].to_numpy(float).copy()
    for sid, rows in det.groupby(det["sample_id"].astype(str)).indices.items():
        base = det.loc[rows, ["x", "y"]].to_numpy(np.float32)
        for other in views[sid][1:]:
            matched_d = np.full(len(base), float(radius))        # a miss counts as "radius away"
            if len(other):
                d = cdist(base, other[:, :2])
                r, c = linear_sum_assignment(np.where(d <= radius, d, 1e6))   # one-to-one
                ok = d[r, c] <= radius
                r, c = r[ok], c[ok]
                matched_d[r] = d[r, c]
                hits[rows[r]] += 1
                peak[rows[r]] += other[c, 2]
            dist[rows] += matched_d
    n = len(VIEWS)
    det["tta_hits"] = hits / n
    det["tta_dist"] = dist / ((n - 1) * radius)
    det["tta_peak"] = peak / n
    return det


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------
def _choose_radius(val, val_views, radii):
    """Give TTA its best shot: radius with the best leave-one-animal-out AUROC on validation."""
    wrong = ~val["is_true"].to_numpy(bool)
    rows = []
    for radius in radii:
        d = add_tta_features(val, val_views, radius)
        oof = np.zeros(len(d))
        for animal in d["animal"].unique():
            held = (d["animal"] == animal).to_numpy()
            oof[held] = C.predict_true(C.fit_logistic(d[~held], TTA_NAMES), d[held])
        rows.append({"radius_px": radius, "val_auroc_false": C.auroc(1 - oof, wrong),
                     "val_ap_false": C.average_precision(1 - oof, wrong)})
    table = pd.DataFrame(rows)
    return float(table.loc[table["val_auroc_false"].idxmax(), "radius_px"]), table


def _doubt(det, models) -> dict:
    scores = {name: 1 - C.predict_true(m, det) for name, m in models.items()}
    scores[RAW] = (1 - det["tta_hits"] + 1e-3 * det["tta_dist"]).to_numpy(float)   # ties: by distance
    return {name: scores[name] for name in (PEAK, RAW, FITTED, OURS, BOTH)}


def compare(val, test, val_views, test_views, radii, out_dir, per_image_review=True, B=1000, seed=0):
    """Returns (radius table, test ranking table, review table, per-animal table) and writes them."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    radius, radius_table = _choose_radius(val, val_views, radii)
    print("TTA matching radius chosen on validation:", radius, "px")
    val = add_tta_features(val, val_views, radius)
    test = add_tta_features(test, test_views, radius)
    models = {name: C.fit_logistic(val, cols) for name, cols in FEATURES.items()}
    scores = _doubt(test, models)

    wrong = ~test["is_true"].to_numpy(bool)
    animals = test["animal"].to_numpy()
    groups = [np.flatnonzero(animals == a) for a in np.unique(animals)]
    rng = np.random.default_rng(seed)
    boot = {name: [] for name in scores}
    for _ in range(B):
        take = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for name, s in scores.items():
            boot[name].append(C.auroc(s[take], wrong[take]))
    rows = []
    for name, s in scores.items():
        d = np.asarray(boot[name]) - np.asarray(boot[OURS])
        rows.append({"score": name, "auroc_false": C.auroc(s, wrong),
                     "lo": np.percentile(boot[name], 2.5), "hi": np.percentile(boot[name], 97.5),
                     "ap_false": C.average_precision(s, wrong),
                     "auroc_minus_ours": C.auroc(s, wrong) - C.auroc(scores[OURS], wrong),
                     "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5)})
    ranking = pd.DataFrame(rows)

    review_rows = []
    for name, s in scores.items():
        doubt = pd.Series(s, index=test.index)
        ranked = doubt.groupby(test["sample_id"]) if per_image_review else doubt
        rank = ranked.rank(ascending=False, pct=True, method="first").to_numpy()
        for f in (0.02, 0.05, 0.1, 0.2):
            seen = rank <= f
            review_rows.append({"score": name, "reviewed_%": 100 * f,
                                "false_found_%": 100 * (wrong & seen).sum() / max(wrong.sum(), 1),
                                "share_false_among_reviewed_%": 100 * wrong[seen].mean()})
    review = pd.DataFrame(review_rows)

    per_animal = pd.DataFrame([{"animal": a, **{n: C.auroc(s[g], wrong[g]) for n, s in scores.items()}}
                               for a, g in zip(np.unique(animals), groups)]) if len(groups) <= 20 else pd.DataFrame()

    radius_table.to_csv(out_dir / "val_radius.csv", index=False)
    ranking.to_csv(out_dir / "test_ranking.csv", index=False)
    review.to_csv(out_dir / "test_review_curve.csv", index=False)
    if len(per_animal):
        per_animal.to_csv(out_dir / "test_per_animal_auroc.csv", index=False)
    keep = test[["sample_id", "animal", "x", "y", "is_true", "tta_hits", "tta_dist", "tta_peak"]].copy()
    for name, s in scores.items():
        keep["doubt: " + name] = s
    keep.to_csv(out_dir / "test_scores.csv", index=False)
    return radius_table, ranking, review, per_animal


# ----------------------------------------------------------------------------
# Cost per image
# ----------------------------------------------------------------------------
def time_costs(images, forward, decode, basin_tol=C.BASIN_TOL, scale=None) -> pd.Series:
    """Mean seconds per image for one forward pass, one decode and our features."""
    forward(images[0])                                              # warm-up
    t = {"forward_s": [], "decode_s": [], "our_features_s": []}
    for img in images:
        a = time.perf_counter(); field = forward(img)
        b = time.perf_counter(); pred, smooth = decode(field)
        c = time.perf_counter(); C.detection_features(field, pred, smooth, **(scale or {"basin_tol": basin_tol}))
        d = time.perf_counter()
        t["forward_s"].append(b - a); t["decode_s"].append(c - b); t["our_features_s"].append(d - c)
    s = pd.Series({k: float(np.mean(v)) for k, v in t.items()})
    s["ours_total_s"] = s.forward_s + s.decode_s + s.our_features_s
    s["tta_total_s"] = 8 * (s.forward_s + s.decode_s)               # matching time not counted
    return s
