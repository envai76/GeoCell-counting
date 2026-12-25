"""
Per-cell reliability read from the offset field (inference only, no extra network).

For every detection, its "basin" is the set of pixels whose vector points to it. The shape of that
basin says how much the field agrees with itself about this cell:
    how many pixels vote for it, how tightly the votes converge, whether the vectors point straight
    at the centre, how completely and how symmetrically the disc around it is filled, and how close
    the local field is to the ideal one (all pixels of a cell mapping to one point).
A small logistic model, fitted on VALIDATION detections only, turns these into P(true cell).

Labels: a detection is true if it is matched to an expert point within 25 px, where matching first
maximises the NUMBER of within-25-px pairs .
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment, minimize
from scipy.spatial import cKDTree


RADIUS = 25.0
BASIN_TOL = 8.0          # a pixel belongs to a basin if its vote lands this close to the detection

SETS = {
    "vote peak only": ["peak_rel"],                      # what a centre-map confidence would give
    "basin size only": ["radius_rel"],                   # the quantity used by the paper's filter
    "peak + size + spacing": ["peak_rel", "radius_rel", "nn_rel"],
    "field geometry": ["peak_rel", "radius_rel", "nn_rel", "votes_rel", "spread", "tight_frac",
                       "straightness", "fill", "asymmetry", "jacobian", "edge"],
}


# ----------------------------------------------------------------------------
# Features of each detection
# ----------------------------------------------------------------------------
def match_count(gt, pred, radius=RADIUS) -> int:
    """Largest number of one-to-one pairs within `radius`."""
    return int(true_flags(gt, pred, radius).sum())


def prf(tp, n_gt, n_pred):
    p, r = tp / max(n_pred, 1), tp / max(n_gt, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def detection_features(field, pred, smooth, basin_tol=BASIN_TOL, tight=2.0, far_px=3.0,
                       edge_cap=50.0) -> pd.DataFrame:
    pred = np.asarray(pred, np.float32).reshape(-1, 2)
    n = len(pred)
    dx, dy = field
    h, w = dx.shape
    mag = np.hypot(dx, dy)
    yy, xx = np.mgrid[:h, :w]
    tx, ty = (xx + dx).astype(np.float32), (yy + dy).astype(np.float32)
    jac2 = np.zeros((h, w), np.float32)
    for target in (tx, ty):
        gy, gx = np.gradient(target)
        jac2 += gx ** 2 + gy ** 2
    valid = (mag > 0.5) & (mag < mag.max() * 0.95)

    vx, vy = xx[valid], yy[valid]
    dest = np.column_stack([tx[valid], ty[valid]])
    vmag, vjac = mag[valid], np.sqrt(jac2[valid])
    vdx, vdy = dx[valid], dy[valid]
    tree = cKDTree(pred)
    dist, owner = tree.query(dest, k=1, distance_upper_bound=basin_tol)
    ok = np.isfinite(dist) & (owner < n)
    order = np.argsort(owner[ok], kind="stable")
    idx = np.flatnonzero(ok)[order]
    bounds = np.searchsorted(owner[ok][order], np.arange(n + 1))

    peaks = maximum_filter(smooth, size=5)
    nn = tree.query(pred, k=2)[0][:, 1] if n > 1 else np.zeros(n)
    rows = []
    for j, (cx, cy) in enumerate(pred):
        s = idx[bounds[j]:bounds[j + 1]]
        px, py = int(np.clip(round(float(cx)), 0, w - 1)), int(np.clip(round(float(cy)), 0, h - 1))
        row = {"x": float(cx), "y": float(cy), "peak": float(peaks[py, px]), "nn": float(nn[j]),
               "edge": float(min(cx, cy, w - 1 - cx, h - 1 - cy, edge_cap)), "votes": int(len(s))}
        if len(s) >= 3:
            radius = float(np.quantile(vmag[s], 0.90))
            rx, ry = cx - vx[s], cy - vy[s]                  # true direction pixel -> centre
            dist_c = np.hypot(rx, ry)
            far = dist_c > far_px
            cos = ((vdx[s] * rx + vdy[s] * ry) / (vmag[s] * dist_c + 1e-6))[far]
            row.update(radius=radius, spread=float(dist[s].mean()), tight_frac=float((dist[s] <= tight).mean()),
                       straightness=float(cos.mean()) if far.any() else 0.0,
                       fill=float(min(len(s) / (np.pi * max(radius, 1.0) ** 2), 2.0)),
                       asymmetry=float(np.hypot(rx.mean(), ry.mean()) / max(radius, 1.0)),
                       jacobian=float(np.median(vjac[s])))
        else:
            row.update(radius=0.0, spread=basin_tol, tight_frac=0.0, straightness=0.0, fill=0.0,
                       asymmetry=1.0, jacobian=2.0)
        rows.append(row)
    out = pd.DataFrame(rows)
    for col, src in (("peak_rel", "peak"), ("radius_rel", "radius"), ("votes_rel", "votes"), ("nn_rel", "nn")):
        out[col] = out[src] / max(float(out[src].median()), 1e-6)       # relative to this image
    return out


def true_flags(gt, pred, radius=RADIUS) -> np.ndarray:
    gt = np.asarray(gt, np.float32).reshape(-1, 2)
    pred = np.asarray(pred, np.float32).reshape(-1, 2)
    flag = np.zeros(len(pred), bool)
    if len(gt) and len(pred):
        d = np.linalg.norm(gt[:, None] - pred[None], axis=2)
        r, c = linear_sum_assignment(np.where(d <= radius, d, 1e6))
        flag[c[d[r, c] <= radius]] = True
    return flag


# ----------------------------------------------------------------------------
# P(true cell): logistic regression (features and their squares), validation only
# ----------------------------------------------------------------------------
def _design(det, names, mu=None, sd=None):
    X = det[names].to_numpy(float)
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.clip((X - mu) / sd, -5, 5)
    return np.column_stack([np.ones(len(Z)), Z, Z ** 2]), mu, sd


def fit_logistic(det, names, lam=1.0) -> dict:
    X, mu, sd = _design(det, names)
    y = det["is_true"].to_numpy(float)

    def loss(w):
        z = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        value = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * lam * np.sum(w[1:] ** 2)
        grad = X.T @ (p - y)
        grad[1:] += lam * w[1:]
        return value, grad

    res = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return {"names": list(names), "mu": mu, "sd": sd, "w": res.x}


def predict_true(model, det) -> np.ndarray:
    X, _, _ = _design(det, model["names"], model["mu"], model["sd"])
    return 1.0 / (1.0 + np.exp(-np.clip(X @ model["w"], -30, 30)))


def auroc(score, positive) -> float:
    positive = np.asarray(positive, bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(score, positive) -> float:
    positive = np.asarray(positive, bool)
    order = np.argsort(-np.asarray(score), kind="stable")
    hit = positive[order]
    precision = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    return float((precision * hit).sum() / max(hit.sum(), 1))


def fit_all(val):
    """One model per feature set + leave-one-animal-out validation scores (to choose the set)."""
    models, rows = {}, []
    for label, names in SETS.items():
        oof = np.zeros(len(val))
        for animal in val["animal"].unique():
            held = (val["animal"] == animal).to_numpy()
            oof[held] = predict_true(fit_logistic(val[~held], names), val[held])
        wrong = ~val["is_true"].to_numpy(bool)
        rows.append({"features": label, "val_auroc_false": auroc(1 - oof, wrong),
                     "val_ap_false": average_precision(1 - oof, wrong)})
        models[label] = fit_logistic(val, names)
    return models, pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Test evaluation
# ----------------------------------------------------------------------------
def ranking_table(test, models, B=1000, seed=0, baseline="vote peak only") -> pd.DataFrame:
    """How well does each score find the false detections? Intervals resample test animals."""
    wrong = ~test["is_true"].to_numpy(bool)
    scores = {label: 1 - predict_true(m, test) for label, m in models.items()}
    animals = test["animal"].to_numpy()
    groups = [np.flatnonzero(animals == a) for a in np.unique(animals)]
    rng = np.random.default_rng(seed)
    boot = {label: [] for label in scores}
    for _ in range(B):
        take = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for label, s in scores.items():
            boot[label].append(auroc(s[take], wrong[take]))
    rows = []
    for label, s in scores.items():
        d = np.asarray(boot[label]) - np.asarray(boot[baseline])
        rows.append({"score": label, "auroc_false": auroc(s, wrong),
                     "lo": np.percentile(boot[label], 2.5), "hi": np.percentile(boot[label], 97.5),
                     "ap_false": average_precision(s, wrong), "share_false": wrong.mean(),
                     f"auroc_minus_{baseline}": auroc(s, wrong) - auroc(scores[baseline], wrong),
                     "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


def review_curve(test, models, fractions=(0.05, 0.1, 0.2, 0.3), per="sample_id") -> pd.DataFrame:
    """An expert reviews the most doubtful X% of each image: what share of the false detections is seen?"""
    rows = []
    wrong = ~test["is_true"].to_numpy(bool)
    for label, m in models.items():
        doubt = pd.Series(1 - predict_true(m, test), index=test.index)
        ranked = doubt.groupby(test[per]) if per else doubt
        rank = ranked.rank(ascending=False, pct=True, method="first").to_numpy()
        for f in fractions:
            seen = rank <= f
            rows.append({"score": label, "reviewed_%": 100 * f,
                         "false_found_%": 100 * (wrong & seen).sum() / max(wrong.sum(), 1),
                         "share_false_among_reviewed_%": 100 * wrong[seen].mean()})
    return pd.DataFrame(rows)


def per_image(det, gt_points, keep, radius=RADIUS) -> pd.DataFrame:
    keep = np.asarray(keep, bool)
    rows = []
    ids = det["sample_id"].astype(str).to_numpy()
    for sid in sorted(gt_points):
        g = det[ids == sid]
        sel = det[(ids == sid) & keep]
        pts = sel[["x", "y"]].to_numpy(np.float32)
        gt = gt_points[str(sid)]
        tp = match_count(gt, pts, radius)
        row = {"sample_id": sid, "animal": g["animal"].iloc[0] if len(g) else sid, "gt": len(gt), "pred": len(pts),
               "rel_err": abs(len(pts) - len(gt)) / max(len(gt), 1), "signed_err": len(pts) - len(gt)}
        row["precision"], row["recall"], row["f1"] = prf(tp, len(gt), len(pts))
        rows.append(row)
    return pd.DataFrame(rows)


def mean_scores(df) -> dict:
    return {"MAPE_%": 100 * df["rel_err"].mean(), "bias": df["signed_err"].mean(), "F1": df["f1"].mean(),
            "precision": df["precision"].mean(), "recall": df["recall"].mean()}


def choose_thresholds(val, val_gt, model, grid=np.arange(0.05, 0.91, 0.025), radius=RADIUS):
    p = predict_true(model, val)
    table = pd.DataFrame([{"threshold": t, **mean_scores(per_image(val, val_gt, p >= t, radius))} for t in grid])
    return {"count": float(table.loc[table["MAPE_%"].idxmin(), "threshold"]),
            "localization": float(table.loc[table["F1"].idxmax(), "threshold"])}


def filtering_table(val, val_gt, test, test_gt, model, radius=RADIUS,
                    paper_label="paper basin-size filter") -> pd.DataFrame:
    """Use P(true) as the filter (threshold chosen on validation) against the paper's size-based filter."""
    thr = choose_thresholds(val, val_gt, model, radius=radius)
    p = predict_true(model, test)
    options = {"no filter": np.ones(len(test), bool),
               paper_label: test["paper_keep"].to_numpy(bool),
               f"reliability, count threshold {thr['count']:.3f}": p >= thr["count"],
               f"reliability, F1 threshold {thr['localization']:.3f}": p >= thr["localization"]}
    return pd.DataFrame([{"filter": k, **mean_scores(per_image(test, test_gt, v, radius))} for k, v in options.items()])


def image_quality(test, test_gt, model) -> dict:
    """Does the mean doubt of an image track how many of its detections are wrong?"""
    doubt = pd.Series(1 - predict_true(model, test), index=test.index).groupby(test["sample_id"]).mean()
    img = per_image(test, test_gt, np.ones(len(test), bool)).set_index("sample_id")
    doubt = doubt.loc[img.index]
    return {"spearman_doubt_vs_precision": float(doubt.rank().corr(img["precision"].rank())),
            "spearman_doubt_vs_count_error": float(doubt.rank().corr(img["rel_err"].rank()))}
