"""
Figures 3 and 4 of the paper, from the saved results of run_rgc.py and run_dsb.py (no GPU).

    python reliability/make_paper_figures.py
writes <GEOCELL_RGC_ROOT>/results/figures/review_curves.pdf and doubtful_cells.png
"""
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rgc"))
import features as C      # noqa: E402
import geocell_rgc as G   # noqa: E402

DSB_ROOT = Path(os.environ.get("GEOCELL_DSB_ROOT", HERE.parent / "dsb2018"))
RGC = G.RESULTS / "reliability_rgc"
DSB = DSB_ROOT / "results" / "reliability_dsb"
FIGS = G.RESULTS / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#ffd400"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})


def review_curves():
    FIGS.mkdir(parents=True, exist_ok=True)
    series = [("field geometry", "Field geometry (ours)", BLUE, "-", "o"),
              ("peak + size + spacing", "Peak + size + spacing", ORANGE, "--", "s"),
              ("vote peak only", "Vote peak only", AQUA, "-.", "^")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), sharey=True)
    for ax, folder, title in ((axes[0], RGC, "(a) RGC, unseen mice"), (axes[1], DSB, "(b) DSB2018 nuclei")):
        table = pd.read_csv(folder / "review_curve.csv")
        for key, label, colour, style, marker in series:
            g = table[table["score"] == key]
            ax.plot(np.r_[0, g["reviewed_%"]], np.r_[0, g["false_found_%"]], color=colour, ls=style,
                    marker=marker, ms=2.6, lw=1.2, label=label)
        ax.plot([0, 50], [0, 50], color="0.55", ls=":", lw=1, label="Random order")
        ax.set_title(title, fontsize=7)
        ax.set_xlim(0, 51)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Detections reviewed (%)")
        ax.grid(color="0.9", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Unmatched found (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.6)
    fig.savefig(FIGS / "review_curves.pdf")
    plt.close(fig)


def load(folder, val_name):
    read = lambda s: pd.read_csv(folder / f"detections_{s}.csv", dtype={"sample_id": str, "animal": str})
    val, test = read(val_name), read("test")
    model = C.fit_all(val)[0]["field geometry"]
    test["p"] = C.predict_true(model, test)
    return test, dict(np.load(folder / "points_test.npz"))


def best_window(det, size, shape, min_true=6):
    """Window of one image with the most detections scored as doubtful (several true ones kept in view)."""
    best, choice = -1, (0, 0)
    for y in range(0, max(shape[0] - size, 0) + 1, 25):
        for x in range(0, max(shape[1] - size, 0) + 1, 25):
            inside = det[det.x.between(x, x + size) & det.y.between(y, y + size)]
            doubtful = int((inside.p < 0.5).sum())
            sure = int((inside.p >= 0.5).sum())
            if doubtful > best and sure >= min_true:
                best, choice = doubtful, (x, y)
    return choice, best


def rgc_image(sample_id, index):
    """Network input of one image, blended from its tiles (padded coordinates)."""
    rows = index[index.sample_id == sample_id]
    h, w = int(rows.y.max()) + 256, int(rows.x.max()) + 256
    total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for row in rows.itertuples(index=False):
        tile = cv2.imread(row.dic_path, cv2.IMREAD_GRAYSCALE)
        total[row.y:row.y + 256, row.x:row.x + 256] += tile
        weight[row.y:row.y + 256, row.x:row.x + 256] += 1
    return (total / np.maximum(weight, 1)).astype(np.uint8)


def draw(ax, image, det, gt, window, size, radius, title):
    x0, y0 = window
    crop = image[y0:y0 + size, x0:x0 + size]
    ax.imshow(crop, cmap="gray", extent=(x0, x0 + crop.shape[1], y0 + crop.shape[0], y0))
    inside = det[det.x.between(x0, x0 + size) & det.y.between(y0, y0 + size)]
    for row in inside.itertuples():
        sure = row.p >= 0.5
        ax.add_patch(plt.Circle((row.x, row.y), radius, fill=False, lw=1.1 if sure else 1.6,
                                ec=BLUE if sure else ORANGE, ls="-" if sure else (0, (2, 1))))
        if not sure:
            ax.text(row.x + radius, row.y - radius, f"{row.p:.2f}", color="white", fontsize=5.5,
                    bbox=dict(fc=ORANGE, ec="none", pad=0.6), clip_on=True)
    g = gt[(gt[:, 0] >= x0) & (gt[:, 0] < x0 + size) & (gt[:, 1] >= y0) & (gt[:, 1] < y0 + size)]
    ax.scatter(g[:, 0], g[:, 1], marker="+", s=20, c=YELLOW, linewidths=1.0)
    ax.set_xlim(x0, x0 + size)
    ax.set_ylim(y0 + size, y0)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def doubtful_cells():
    index = pd.read_csv(G.TILE_INDEX)
    index["sample_id"] = index["sample_id"].astype(str)
    rgc, rgc_gt = load(RGC, "validation")
    dsb, dsb_gt = load(DSB, "val")
    cfg = json.loads((HERE.parent / "dsb2018" / "config.json").read_text())
    data_root = Path(cfg["data_root"])
    data_root = data_root if data_root.is_absolute() else DSB_ROOT / data_root

    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05))
    # RGC: for each region the image with the largest number of doubtful detections
    for ax, region, title in ((axes[0], "C", "(a) RGC, central"), (axes[1], "M", "(b) RGC, middle"),
                              (axes[2], "P", "(c) RGC, peripheral")):
        doubtful = rgc[(rgc.p < 0.5) & rgc.sample_id.str.split("-").str[2].eq(region)]
        sid = doubtful.sample_id.value_counts().index[0]
        det = rgc[rgc.sample_id == sid]
        image = rgc_image(sid, index)
        window, _ = best_window(det, 320, image.shape)
        draw(ax, image, det, rgc_gt[sid], window, 320, 20, title)
    # DSB: an image with a readable number of doubtful detections, most of them false
    t = dsb.assign(low=dsb.p < 0.5, sure=dsb.p >= 0.5, caught=(dsb.p < 0.5) & ~dsb.is_true)
    counts = t.groupby("sample_id")[["low", "sure", "caught"]].sum()
    sid = counts[(counts.low <= 10) & (counts.sure >= 15)].caught.idxmax()
    det = dsb[dsb.sample_id == sid]
    image = cv2.imread(str(data_root / sid / "images" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(data_root / sid)
    size = min(256, min(image.shape))
    window, _ = best_window(det, size, image.shape, min_true=3)
    draw(axes[3], image, det, dsb_gt[sid], window, size, 8, "(d) DSB2018")

    handles = [Line2D([], [], color=BLUE, lw=1.2, label="detection, P(match) $\\geq$ 0.5"),
               Line2D([], [], color=ORANGE, lw=1.6, ls="--", label="doubtful, P(match) < 0.5"),
               Line2D([], [], color=YELLOW, marker="+", ls="none", ms=6, label="expert point")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="0.35",
               edgecolor="none", labelcolor="white", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95), w_pad=0.4)
    fig.savefig(FIGS / "doubtful_cells.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    review_curves()
    doubtful_cells()
    print("written to", FIGS)
