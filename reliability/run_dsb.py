"""
Per-cell reliability on DSB2018 (inference only, no training).

    python reliability/run_dsb.py              detections + all tables
    python reliability/run_dsb.py --tta        also the eight-view test-time augmentation comparison

By default data, checkpoint and outputs are taken from dsb2018/ (see dsb2018/config.json);
--root, --config and --checkpoint point elsewhere.
Results: <root>/results/reliability_dsb/ . Detections are cached: a second run needs no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dsb2018"))

import analysis                                                  # noqa: E402
import features as C                                             # noqa: E402
import test_time_augmentation as T                               # noqa: E402
from geocell.data import image_path, load_instances, read_gray   # noqa: E402
from geocell.inference import decode as decode_field, predict_full_image   # noqa: E402
from geocell.metrics import instance_centroids                   # noqa: E402
from geocell.model import OffsetFieldModel                       # noqa: E402

RADIUS = 10.0                                                     # matching tolerance, px
SCALE = dict(basin_tol=3.0, tight=1.0, far_px=1.0, edge_cap=20.0)  # RGC values x ~0.37
GATE_DILATION = 6                                                 # chosen on validation (notebook 06)


def foreground_mask(image, dilation_radius=GATE_DILATION):
    import cv2
    image_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(image_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = max(3, min(image.shape) // 32)
    border = np.concatenate([image_u8[:bw].ravel(), image_u8[-bw:].ravel(),
                             image_u8[:, :bw].ravel(), image_u8[:, -bw:].ravel()])
    fg = image_u8 > threshold if np.median(border) <= threshold else image_u8 <= threshold
    mask = fg.astype(np.uint8)
    if dilation_radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation_radius + 1,) * 2)
        mask = cv2.dilate(mask, k)
    return mask.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=os.environ.get("GEOCELL_DSB_ROOT", str(HERE.parent / "dsb2018")),
                        help="folder with data/ and outputs/ (or set GEOCELL_DSB_ROOT)")
    parser.add_argument("--config", help="default: dsb2018/config.json; its relative paths are read from <root>")
    parser.add_argument("--checkpoint", help="default: <output_dir>/checkpoints/best_localization.pt")
    parser.add_argument("--tta", action="store_true", help="also compare with test-time augmentation")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    config = Path(args.config).resolve() if args.config else HERE.parent / "dsb2018" / "config.json"
    os.chdir(root)                                  # the paths in the config are relative to the root
    cfg = json.loads(config.read_text(encoding="utf-8"))
    for key in ("data_root", "split_file", "output_dir"):
        cfg[key] = str((root / cfg[key]).resolve())
    checkpoint = Path(args.checkpoint or Path(cfg["output_dir"]) / "checkpoints" / "best_localization.pt")
    inference = json.loads((HERE / "configs" / "dsb_decoder.json").read_text(encoding="utf-8"))
    splits = json.loads(Path(cfg["split_file"]).read_text())
    out = root / "results" / "reliability_dsb"
    out.mkdir(parents=True, exist_ok=True)

    state = {}

    def forward(image):
        if "model" not in state:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = OffsetFieldModel(cfg["input_channels"], cfg["feature_size"], cfg["max_offset"]).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["model"])
            state.update(model=model.eval(), device=device)
        return predict_full_image(state["model"], image, state["device"], cfg["tile_size"],
                                  cfg["tile_stride"], cfg["amp"]).astype(np.float32)

    def decode(field):
        res = decode_field(field, inference)
        return res["centroids"], res["vote_smooth"]

    def load_image(sid):
        return read_gray(image_path(Path(cfg["data_root"]) / sid))

    def collect(split):
        det_path, pts_path = out / f"detections_{split}.csv", out / f"points_{split}.npz"
        if det_path.exists() and pts_path.exists():
            return pd.read_csv(det_path, dtype={"sample_id": str, "animal": str}), dict(np.load(pts_path))
        frames, points = [], {}
        for k, sid in enumerate(splits[split], 1):
            image = load_image(sid)
            points[sid] = instance_centroids(load_instances(Path(cfg["data_root"]) / sid))
            field = forward(image)
            pred, smooth = decode(field)
            pred = np.asarray(pred, np.float32).reshape(-1, 2)
            if len(pred) == 0:
                continue
            df = C.detection_features(field, pred, smooth, **SCALE)
            gate = foreground_mask(image)
            xy = np.rint(pred).astype(int)
            xy[:, 0] = np.clip(xy[:, 0], 0, gate.shape[1] - 1)
            xy[:, 1] = np.clip(xy[:, 1], 0, gate.shape[0] - 1)
            df.insert(0, "sample_id", sid)
            df.insert(1, "animal", sid)             # no animals: the image is the resampling unit
            df["is_true"] = C.true_flags(points[sid], pred, RADIUS)
            df["paper_keep"] = gate[xy[:, 1], xy[:, 0]]
            frames.append(df)
            if k % 20 == 0 or k == len(splits[split]):
                print(f"{split}: {k}/{len(splits[split])}", flush=True)
        det = pd.concat(frames, ignore_index=True)
        det.to_csv(det_path, index=False)
        np.savez_compressed(pts_path, **points)
        return det, points

    val, val_gt = collect("val")
    test, test_gt = collect("test")
    analysis.run(val, val_gt, test, test_gt, out, radius=RADIUS, gated=True, has_animals=False)
    if args.tta:
        tta = out / "tta"
        tta.mkdir(parents=True, exist_ok=True)
        sample = [load_image(s) for s in sorted(test["sample_id"].unique())[:20]]
        T.time_costs(sample, forward, decode, scale=SCALE).to_csv(tta / "time_per_image.csv")
        val_views = T.collect_views(val, tta / "views" / "val", load_image, forward, decode, "val")
        test_views = T.collect_views(test, tta / "views" / "test", load_image, forward, decode, "test")
        for table in T.compare(val, test, val_views, test_views, (2, 3, 5, 7, 10), tta, per_image_review=False):
            if len(table):
                print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
