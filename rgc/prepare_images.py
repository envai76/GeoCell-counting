"""
RGC images as the networks see them ("DIC-like"), made from the fluorescence images.

    python rgc/prepare_images.py structured
        <data root>/RGC-Structured-Raw/images/*.tif
        -> RGC-Structured-Raw/dic_images/<name>_dic.png             then run notebooks 01 and 02

    python rgc/prepare_images.py approx
        <data root>/RGC-Approx/{train,test}/{orig,gt,regions}
        -> <split>/tiled_output_v2/{dic_matched_tiles,regions_tiles,centroids_tiles}     then run notebook 03

The data root is GEOCELL_RGC_ROOT (default: the current folder), or pass --root.

DIC-like conversion: input + 127 + 0.5 * (Sobel gradient magnitude scaled to 0..255), saturated at 255.
For the RGC-Approx training tiles the result is also contrast-matched to the RGC-Structured images, using
the intensity percentiles stored in configs/dic_reference_percentiles.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
SHADING_STRENGTH = 0.5
PADDED_SIZE = 1406                            # 1400 px images, zero-padded
TILE_SIZE = 256
STARTS = (0, 230, 460, 690, 920, 1150)        # 36 overlapping tiles per image


def dic_like(image: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX)
    shading = np.ones_like(image, dtype=np.float64) * 127
    shading += SHADING_STRENGTH * magnitude
    return cv2.add(image, shading.astype(np.uint8))


def match_contrast(image: np.ndarray, percentiles, target) -> np.ndarray:
    """Piecewise-linear map that moves the image's intensity percentiles onto the target values."""
    source = np.percentile(image.reshape(-1), percentiles).astype(np.float32)
    source = np.maximum.accumulate(source)
    for i in range(1, len(source)):
        if source[i] <= source[i - 1]:
            source[i] = source[i - 1] + 1e-3
    matched = np.interp(image.astype(np.float32), source, np.asarray(target, np.float32))
    return np.clip(matched, 0, 255).astype(np.uint8)


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}")
    return image


def sample_name(path: Path) -> str:
    """File name without its (possibly doubled) extension and role suffix."""
    name = re.sub(r"(\.(png|tif|tiff|jpg|jpeg|bmp))+$", "", path.name, flags=re.IGNORECASE)
    return re.sub(r"_(dic|regions|centroids)$", "", name, flags=re.IGNORECASE)


def images_in(folder: Path) -> dict:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")
    return {sample_name(p): p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_SUFFIXES}


def write_tiles(image: np.ndarray, folder: Path, name: str) -> None:
    height, width = image.shape
    top, left = (PADDED_SIZE - height) // 2, (PADDED_SIZE - width) // 2
    padded = cv2.copyMakeBorder(image, top, PADDED_SIZE - height - top, left, PADDED_SIZE - width - left,
                                cv2.BORDER_CONSTANT, value=0)
    folder.mkdir(parents=True, exist_ok=True)
    tiles = [(x, y) for y in STARTS for x in STARTS]
    for k, (x, y) in enumerate(tiles):
        cv2.imwrite(str(folder / f"{name}_{k:03d}_x{x}_y{y}.png"), padded[y:y + TILE_SIZE, x:x + TILE_SIZE])


def structured(root: Path) -> None:
    source = root / "RGC-Structured-Raw" / "images"
    target = root / "RGC-Structured-Raw" / "dic_images"
    target.mkdir(parents=True, exist_ok=True)
    images = images_in(source)
    for name, path in images.items():
        cv2.imwrite(str(target / f"{name}_dic.png"), dic_like(read_gray(path)))
    print(f"wrote {len(images)} images to {target}")


def approx(root: Path) -> None:
    reference = json.loads((HERE / "configs" / "dic_reference_percentiles.json").read_text(encoding="utf-8"))
    for split in ("train", "test"):               # "test" is used as validation by notebook 03
        base = root / "RGC-Approx" / split
        originals, dots, regions = (images_in(base / d) for d in ("orig", "gt", "regions"))
        missing = sorted(set(originals) - (set(dots) & set(regions)))
        if missing:
            raise FileNotFoundError(f"{split}: no point map or region mask for {missing[:5]}")
        out = base / "tiled_output_v2"
        for name, path in originals.items():
            matched = match_contrast(dic_like(read_gray(path)), reference["percentiles"], reference["values"])
            write_tiles(matched, out / "dic_matched_tiles", name)
            write_tiles(read_gray(regions[name]), out / "regions_tiles", name)
            write_tiles(read_gray(dots[name]), out / "centroids_tiles", name)
        print(f"{split}: {len(originals)} images, {len(originals) * len(STARTS) ** 2} tiles of each kind -> {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("structured", "approx"))
    parser.add_argument("--root", default=os.environ.get("GEOCELL_RGC_ROOT", "."), help="data root")
    args = parser.parse_args()
    (structured if args.dataset == "structured" else approx)(Path(args.root).resolve())


if __name__ == "__main__":
    main()
