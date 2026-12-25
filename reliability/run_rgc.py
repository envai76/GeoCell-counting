"""
Per-cell reliability on RGC-Structured (inference only, no training).

    set GEOCELL_RGC_ROOT to the RGC data root (see docs/DATA_LAYOUT.md), then
    python reliability/run_rgc.py            detections (GPU) + all tables
    python reliability/run_rgc.py --tta      also the eight-view test-time augmentation comparison

Results: <GEOCELL_RGC_ROOT>/results/reliability_rgc/ . Detections are cached: a second run needs no GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rgc"))

import analysis                          # noqa: E402
import features as C                     # noqa: E402
import geocell_rgc as G                  # noqa: E402
import test_time_augmentation as T       # noqa: E402

OUT = G.RESULTS / "reliability_rgc"
CHECKPOINT = Path(os.environ.get("GEOCELL_CHECKPOINT",
                                 G.RUNS / "rgc_structured_geocell" / "checkpoints" / "best_loss.pt"))


def network():
    """Returns (load_image, forward, decode) for the trained model."""
    device = G.get_device()
    frozen = G.load_frozen_config()
    model = G.build_offset_model().to(device)
    G.load_state(model, CHECKPOINT, device)
    model.eval()
    index = pd.read_csv(G.TILE_INDEX)
    index["sample_id"] = index["sample_id"].astype(str)

    def load_image(sid):
        return G.reconstruct_dic(G.sample_rows(index, sid))

    def forward(image):
        return G.predict_array(model, image, device)

    def decode(field):
        pred, _, smooth, _ = G.decode(field, frozen["decoder"])
        return pred, smooth

    return load_image, forward, decode, frozen, index


def collect(split, net=None):
    """Every candidate detection of a split with its features and matched/unmatched label."""
    det_path, pts_path = OUT / f"detections_{split}.csv", OUT / f"points_{split}.npz"
    if det_path.exists() and pts_path.exists():
        return pd.read_csv(det_path, dtype={"sample_id": str, "animal": str}), dict(np.load(pts_path))
    load_image, forward, decode, frozen, index = net or network()
    manifest = G.load_manifest()
    ids = sorted(index.loc[index["split"] == split, "sample_id"].unique())
    OUT.mkdir(parents=True, exist_ok=True)
    frames, points = [], {}
    for k, sid in enumerate(ids, 1):
        gt = G.read_gt_points(manifest.loc[sid]["centroid_path"])
        field = forward(load_image(sid))
        pred, smooth = decode(field)
        radii = G.offset_basin_radii(field, pred)
        threshold = G.crowding_threshold(radii, pred, frozen)
        df = C.detection_features(field, pred, smooth)
        df.insert(0, "sample_id", sid)
        df.insert(1, "animal", str(manifest.loc[sid]["animal"]))
        df["is_true"] = C.true_flags(gt, pred)
        df["paper_keep"] = radii >= threshold["adaptive_minimum_radius"]
        frames.append(df)
        points[sid] = gt
        if k % 20 == 0 or k == len(ids):
            print(f"{split}: {k}/{len(ids)}", flush=True)
    det = pd.concat(frames, ignore_index=True)
    det.to_csv(det_path, index=False)
    np.savez_compressed(pts_path, **points)
    return det, points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tta", action="store_true", help="also compare with test-time augmentation")
    args = parser.parse_args()
    val, val_gt = collect("validation")
    test, test_gt = collect("test")
    analysis.run(val, val_gt, test, test_gt, OUT, radius=25.0, gated=False, has_animals=True)
    if args.tta:
        load_image, forward, decode, *_ = network()
        out = OUT / "tta"
        out.mkdir(parents=True, exist_ok=True)
        sample = [load_image(s) for s in sorted(test["sample_id"].unique())[:5]]
        T.time_costs(sample, forward, decode).to_csv(out / "time_per_image.csv")
        val_views = T.collect_views(val, out / "views" / "validation", load_image, forward, decode, "validation")
        test_views = T.collect_views(test, out / "views" / "test", load_image, forward, decode, "test")
        for table in T.compare(val, test, val_views, test_views, (4, 7, 10, 15, 25), out, per_image_review=True):
            if len(table):
                print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
