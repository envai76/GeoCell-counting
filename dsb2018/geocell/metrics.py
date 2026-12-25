from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def instance_centroids(labels: np.ndarray) -> np.ndarray:
    points = []
    for label in np.unique(labels):
        if label == 0:
            continue
        ys, xs = np.where(labels == label)
        if len(xs):
            points.append((xs.mean(), ys.mean()))
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


def foreground_overlap_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Pixel-level foreground Dice and IoU (not instance aware)."""
    gt_fg, pred_fg = gt > 0, pred > 0
    intersection = int(np.logical_and(gt_fg, pred_fg).sum())
    gt_area, pred_area = int(gt_fg.sum()), int(pred_fg.sum())
    union = int(np.logical_or(gt_fg, pred_fg).sum())
    return {
        "foreground_dice": 2.0 * intersection / max(gt_area + pred_area, 1),
        "foreground_iou": intersection / max(union, 1),
    }


def instance_iou_matrix(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt_ids = np.unique(gt); gt_ids = gt_ids[gt_ids != 0]
    pred_ids = np.unique(pred); pred_ids = pred_ids[pred_ids != 0]
    matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    if not len(gt_ids) or not len(pred_ids):
        return matrix, gt_ids, pred_ids
    pred_lookup = {int(label): index for index, label in enumerate(pred_ids)}
    pred_areas = np.asarray([(pred == label).sum() for label in pred_ids])
    for gi, gid in enumerate(gt_ids):
        gt_mask = gt == gid
        gt_area = int(gt_mask.sum())
        overlap_ids, counts = np.unique(pred[gt_mask], return_counts=True)
        for pid, intersection in zip(overlap_ids, counts):
            if pid == 0:
                continue
            pi = pred_lookup[int(pid)]
            union = gt_area + int(pred_areas[pi]) - int(intersection)
            matrix[gi, pi] = intersection / max(union, 1)
    return matrix, gt_ids, pred_ids


def object_metrics_at_iou(gt: np.ndarray, pred: np.ndarray, threshold: float) -> dict:
    """One-to-one instance precision/recall/F1 at a fixed IoU threshold."""
    iou, gt_ids, pred_ids = instance_iou_matrix(gt, pred)
    if iou.size:
        rows, cols = linear_sum_assignment(-iou)
        tp = int((iou[rows, cols] > threshold).sum())
    else:
        tp = 0
    fp, fn = len(pred_ids) - tp, len(gt_ids) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    kaggle_precision = tp / max(tp + fp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "kaggle_precision": kaggle_precision}


def dsb2018_competition_score(gt: np.ndarray, pred: np.ndarray) -> dict:
    """Official image score: mean TP/(TP+FP+FN) over IoU thresholds 0.50:0.05:0.95."""
    thresholds = np.arange(0.50, 1.00, 0.05)
    values = [object_metrics_at_iou(gt, pred, float(t))["kaggle_precision"] for t in thresholds]
    result = {f"dsb_precision_iou_{t:.2f}": value for t, value in zip(thresholds, values)}
    result["dsb_competition_score"] = float(np.mean(values))
    return result


def relative_localization_metrics(gt_labels: np.ndarray, pred_points: np.ndarray,
                                  delta: float = 0.5) -> dict:
    """DCNet-style matching using delta times each GT nucleus equivalent diameter."""
    gt_points, diameters = [], []
    for label in np.unique(gt_labels):
        if label == 0:
            continue
        ys, xs = np.where(gt_labels == label)
        if not len(xs):
            continue
        gt_points.append((xs.mean(), ys.mean()))
        diameters.append(2.0 * np.sqrt(len(xs) / np.pi))
    gt_points = np.asarray(gt_points, dtype=np.float32).reshape(-1, 2)
    diameters = np.asarray(diameters, dtype=np.float32)
    pred_points = np.asarray(pred_points, dtype=np.float32).reshape(-1, 2)
    if not len(gt_points) or not len(pred_points):
        tp = 0
    else:
        distances = np.linalg.norm(gt_points[:, None, :] - pred_points[None, :, :], axis=2)
        normalized = distances / np.maximum(diameters[:, None], 1e-6)
        rows, cols = linear_sum_assignment(np.where(normalized <= delta, normalized, 1e6))  # most pairs within delta first
        tp = int((normalized[rows, cols] <= delta).sum())
    fp, fn = len(pred_points) - tp, len(gt_points) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    ap = tp / max(tp + fp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1, "ap": ap}


def localization_metrics(gt: np.ndarray, pred: np.ndarray, tolerance: float = 5.0) -> dict:
    if len(gt) == 0 or len(pred) == 0:
        tp = 0
        return {"tp": tp, "fp": len(pred), "fn": len(gt), "precision": 0.0,
                "recall": 0.0, "f1": 0.0, "mean_distance": np.nan}
    distances = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(np.where(distances <= tolerance, distances, 1e6))  # most pairs within tolerance first
    accepted = distances[rows, cols] <= tolerance
    tp = int(accepted.sum())
    precision = tp / max(len(pred), 1)
    recall = tp / max(len(gt), 1)
    return {"tp": tp, "fp": len(pred)-tp, "fn": len(gt)-tp, "precision": precision,
            "recall": recall, "f1": 2*precision*recall/max(precision+recall, 1e-8),
            "mean_distance": float(distances[rows[accepted], cols[accepted]].mean()) if tp else np.nan}


def segmentation_metrics(gt: np.ndarray, pred: np.ndarray, iou_threshold: float = 0.5) -> dict:
    gt_ids = np.unique(gt); gt_ids = gt_ids[gt_ids != 0]
    pred_ids = np.unique(pred); pred_ids = pred_ids[pred_ids != 0]
    if not len(gt_ids) or not len(pred_ids):
        return {"aji": 0.0, "dq": 0.0, "sq": 0.0, "pq": 0.0,
                "mean_matched_iou": 0.0}
    intersections = np.zeros((len(gt_ids), len(pred_ids)), np.float64)
    unions = np.zeros_like(intersections)
    gt_areas = np.array([(gt == i).sum() for i in gt_ids])
    pred_areas = np.array([(pred == i).sum() for i in pred_ids])
    for gi, gid in enumerate(gt_ids):
        overlap_ids, counts = np.unique(pred[gt == gid], return_counts=True)
        for pid, inter in zip(overlap_ids, counts):
            if pid == 0:
                continue
            pi = int(np.searchsorted(pred_ids, pid))
            intersections[gi, pi] = inter
            unions[gi, pi] = gt_areas[gi] + pred_areas[pi] - inter
    iou = intersections / np.maximum(unions, 1)
    rows, cols = linear_sum_assignment(-iou)
    matched = iou[rows, cols] >= iou_threshold
    tp = int(matched.sum()); fp = len(pred_ids)-tp; fn = len(gt_ids)-tp
    matched_iou = iou[rows[matched], cols[matched]]
    dq = float(tp / max(tp + 0.5*fp + 0.5*fn, 1e-8))
    sq = float(matched_iou.mean()) if tp else 0.0
    pq = dq * sq
    used_g, used_p = rows[matched], cols[matched]
    aji_inter = intersections[used_g, used_p].sum()
    aji_union = unions[used_g, used_p].sum()
    aji_union += gt_areas[np.setdiff1d(np.arange(len(gt_ids)), used_g)].sum()
    aji_union += pred_areas[np.setdiff1d(np.arange(len(pred_ids)), used_p)].sum()
    return {"aji": float(aji_inter/max(aji_union, 1)), "dq": dq, "sq": sq, "pq": pq,
            "mean_matched_iou": sq}
