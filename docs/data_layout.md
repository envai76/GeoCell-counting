# Data layout

No images, annotations or weights are included in this repository.

## RGC

Set `GEOCELL_RGC_ROOT` to a working folder:

```text
<data root>/
  RGC-Approx/                  train/, test/, eval/ (see below); manual counts in manual_counts.csv
  RGC-Structured-Raw/          images/, dots/, Regions/; dic_images/ is written by rgc/prepare_images.py
  RGC-Structured-Splits/       rgc_structured_manifest.csv   (written by rgc/01)
  RGC-Structured-Prepared/     tiles and tile_index.csv      (written by rgc/02)
  experiments/runs/            checkpoints, one folder per training run
  results/                     reliability results and figures
```

RGC-Approx follows the `Dataset/` folder of [XGB_UNetFuse](https://github.com/envai76/XGB_UNetFuse):
`train/` and `test/` hold `orig/`, `gt/` (point maps), `regions/` and `dic/`; `eval/` holds `orig/` and `dic/`.
`test/` is used for validation and `eval/` is the held-out test set. The `dic/` images are used for
evaluation (rgc/12, 13); the contrast-matched training tiles are written by
`python rgc/prepare_images.py approx`. The manual-count table is
`match_auto_and_manaull_counts_corrected_high_discrepancy.csv`.

| Run folder in `experiments/runs/` | Written by |
|---|---|
| `rgc_approx_baseline` | rgc/03 |
| `rgc_structured_finetune` | rgc/04 |
| `rgc_structured_geocell` | rgc/05 (the GeoCell model) |

Columns used from the two index files:

- manifest: `sample_id, animal, eye, region, split, dic_path, centroid_path, region_path`
- tile index: `sample_id, animal, split, x, y, dic_path, gt_path, region_path, valid_path, offset_path, weight_path`

Optional variables:

| Variable | Meaning |
|---|---|
| `GEOCELL_RGC_APPROX_COUNTS` | manual-count CSV of RGC-Approx |
| `GEOCELL_RGC_MANIFEST`, `GEOCELL_RGC_TILE_INDEX` | index files kept elsewhere (used by `geocell_rgc.py`) |
| `GEOCELL_CHECKPOINT` | weights used by `reliability/run_rgc.py` |

## DSB2018

Paths in `dsb2018/config.json` are relative to `dsb2018/`: `data/processed`, `data/splits.json` and
`outputs/dsb2018_geocell`. Download instructions are in `dsb2018/DATA_SOURCE.md`; notebook 02 (or
`prepare_data.py`) creates the folders.

To keep data and outputs somewhere else, set `GEOCELL_DSB_ROOT` (or pass `--root`) for the reliability
scripts.

## Sharing weights

Do not publish training checkpoints: they hold the optimizer state and settings that can contain local
paths. Make a weights-only copy first:

```bash
python tools/export_weights.py <checkpoint.pt> geocell_weights.pt
```
