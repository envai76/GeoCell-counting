# GeoCell: Cell Counting with Per-Cell Reliability from a Single Offset Field

GeoCell learns one two-channel offset field from approximate point annotations. Every foreground pixel
votes for the centre of its cell; the votes give the counts and locations, and the shape of each vote basin
says how likely that detection is to match an annotated cell, **P(match)**, without an extra network or
extra forward passes.

## Layout

```text
rgc/           retinal ganglion cells: data preparation, training, decoder tuning, evaluation
  prepare_images.py  fluorescence images to DIC-like images and training tiles
  geocell_rgc.py   the same pipeline as an importable module
  configs/         frozen decoder settings and animal-level splits
dsb2018/       DSB2018 nuclei
  geocell/         network, losses, dataset, decoding, metrics
  notebooks/       run in numerical order
reliability/   P(match), comparison with test-time augmentation, calibration, paper figures
robustness/    support radius, loss ablation, decoder sensitivity, click noise, runtime
tools/         export_weights (weights-only copy of a checkpoint)
docs/          data layout
```

Every step can be run from a notebook. The steps that also exist as `.py` scripts hold the same code in
both forms. Shared code (`rgc/geocell_rgc.py`, `reliability/features.py`, `reliability/analysis.py`,
`reliability/test_time_augmentation.py`, `dsb2018/geocell/`) is imported by both.

Data, trained weights and result files are not part of this repository.

## Install

Python 3.10 and a CUDA GPU for training and inference.

```bash
pip install -r requirements.txt
```

Data folders and environment variables are described in [docs/data_layout.md](docs/data_layout.md).

## RGC experiments

The networks work on DIC-like images made from the fluorescence images. Make them first, with
`rgc/00_prepare_images.ipynb` or:

```bash
python rgc/prepare_images.py structured    # before notebooks 01 and 02
python rgc/prepare_images.py approx        # before notebook 03
```

RGC-Approx (images, point maps, region masks and counts) is in
[XGB_UNetFuse](https://github.com/envai76/XGB_UNetFuse). Then run the notebooks in `rgc/` in order. The paper calls the model of notebook 03 **GeoCell-V1** and the
model of notebook 05 **GeoCell**.

| Notebooks | Step |
|---|---|
| 01, 02 | animal-level splits, training tiles |
| 03 | initial model on RGC-Approx |
| 04, 05 | fine-tuning on RGC-Structured, refinement with hard-background, sink and overlap losses |
| 06 | effect of the refinement on validation |
| 07, 08, 09 | decoder thresholds on validation: fixed, scale-adaptive, crowding-aware |
| 10, 11 | frozen evaluation and Bland-Altman analysis |
| 12, 13 | evaluation on RGC-Approx |
| 14 | Cellpose-SAM baseline on RGC-Structured |

Notebooks 10, 12 and 13 read the decoder settings written by notebook 09. To skip the tuning, copy
`rgc/configs/decoder.json` to
`<data root>/experiments/validation_crowding_aware_threshold/frozen_crowding_basin_config.json`.

## DSB2018 experiments

Run `dsb2018/notebooks/` from 01 to 11. Notebook 03 trains the initial model that notebook 04 starts from;
04 is the model reported in the paper. Notebooks 09 and 10 derive coarse cell regions from the vote
destinations; notebook 11 is the fixed-radius disc baseline they are compared with.
See [dsb2018/DATA_SOURCE.md](dsb2018/DATA_SOURCE.md) for the dataset.

## Per-cell reliability (no training)

Run `01_rgc_reliability`, `02_dsb_reliability` and `03_paper_figures` in `reliability/`, or:

```bash
python reliability/run_rgc.py --tta
python reliability/run_dsb.py --tta
python reliability/make_paper_figures.py
```

The first run of each script stores every candidate detection with its basin features; later runs need no
GPU. Leave out `--tta` to skip the eight-view comparison.

| In the paper | File written by `run_rgc.py` / `run_dsb.py` |
|---|---|
| finding unmatched detections (AUROC) | `auroc_vs_vote_peak.csv`, `tta/test_ranking.csv` |
| review curves | `review_curve.csv` |
| P(match) as the detection filter | `filtering.csv`, `filtering_paired_ci.csv` |
| groups of cues | `cue_groups.csv` |
| calibration | `calibration.csv`, `calibration_bins.csv` |
| threshold chosen on out-of-fold predictions | `threshold_leave_one_out.csv` |

## Robustness

| Folder | Experiment |
|---|---|
| `robustness/support_radius` | training support of 15 or 35 px instead of 25 |
| `robustness/loss_ablation` | without the sink or the hard-background losses |
| `robustness/decoder_sensitivity` | merge distance, vote smoothing, peak threshold and distance |
| `robustness/click_displacement` | retraining with displaced clicks: `click_displacement.ipynb` or `python run_click_displacement.py --sigma 5` |
| `robustness/runtime` | parameters, memory, time per image |

## Not included

The U-Net, Light-U-Net and Cellpose 2.0 rows of the RGC-Approx comparison come from earlier work and are
not reproduced by this repository.
