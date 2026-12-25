"""
Every reliability number of the paper, from saved detections (CPU only).

Writes to <out>/:
  auroc_vs_vote_peak.csv, auroc_vs_peak_size_spacing.csv   finding unmatched detections (Table III)
  review_curve.csv                                          share found when the doubtful are reviewed first (Fig. 3)
  filtering.csv, filtering_paired_ci.csv                    P(match) as the detection filter (Table V)
  cue_groups.csv                                            one group of cues added to the vote peak (Table VI)
  auroc_per_animal.csv                                      RGC only
  by_region.csv                                             RGC only: scores within each retinal region (Table IV)
  calibration.csv, calibration_bins.csv                     Brier score, ECE
  threshold_leave_one_out.csv                               threshold chosen on out-of-fold validation predictions
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import features as C

GRID = np.arange(0.05, 0.91, 0.025)
CUE_GROUPS = {
    "vote peak only": [],
    "+ size and spacing": ["radius_rel", "nn_rel"],
    "+ convergence": ["votes_rel", "spread", "tight_frac"],
    "+ basin shape": ["straightness", "fill", "asymmetry", "jacobian"],
    "+ border distance": ["edge"],
}


def bootstrap_indices(animals, rng, B):
    """Hierarchical resampling: animals, then images within each animal."""
    uniq = sorted(set(animals))
    groups = {a: np.flatnonzero(np.asarray(animals) == a) for a in uniq}
    for _ in range(B):
        drawn = rng.choice(len(uniq), len(uniq), replace=True)
        parts = []
        for d in drawn:
            g = groups[uniq[d]]
            parts.append(rng.choice(g, len(g), replace=True))
        yield np.concatenate(parts)


def paired_ci(a, b, animals, hierarchical):
    """Mean of a - b per image with a 95% interval (RGC: animals then images; DSB: images)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(0)
    if hierarchical:
        draws = [d[i].mean() for i in bootstrap_indices(list(animals), rng, 10000)]
    else:
        draws = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    return d.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def filtering(val, val_gt, test, test_gt, model, radius, gated, hierarchical):
    """Table V. `gated` = the DSB2018 case, where the paper's filter is a foreground gate."""
    p = C.predict_true(model, test)
    own = test["paper_keep"].to_numpy(bool)
    keeps = {"no filter": np.ones(len(test), bool)}
    if gated:
        keeps["foreground gate"] = own
        thr = C.choose_thresholds(val[val["paper_keep"]].reset_index(drop=True), val_gt, model, radius=radius)
        keeps[f"gate and P(match) >= {thr['localization']:.3f}"] = own & (p >= thr["localization"])
        reference = "foreground gate"
    else:
        keeps["basin size, crowding-aware"] = own
        thr = C.choose_thresholds(val, val_gt, model, radius=radius)
        keeps[f"P(match) >= {thr['count']:.3f}"] = p >= thr["count"]
        reference = "basin size, crowding-aware"
    images = {k: C.per_image(test, test_gt, v, radius).reset_index(drop=True) for k, v in keeps.items()}
    table = pd.DataFrame([{"filter": k, **C.mean_scores(v)} for k, v in images.items()]).drop(columns=[], errors="ignore")
    chosen = list(images)[-1]
    rows = []
    for name, a, b in ((f"{chosen} minus {reference}", chosen, reference), (f"{reference} minus no filter", reference, "no filter")):
        for column, label in (("rel_err", "MAPE_%"), ("f1", "F1_%")):
            mean, lo, hi = paired_ci(100 * images[a][column], 100 * images[b][column], images[a]["animal"], hierarchical)
            rows.append({"comparison": name, "metric": label, "difference": mean, "lo": lo, "hi": hi})
    return table, pd.DataFrame(rows)


def cue_groups(val, test):
    wrong = ~test["is_true"].to_numpy(bool)
    rows = []
    for name, extra in CUE_GROUPS.items():
        cols = ["peak_rel"] + extra
        rows.append({"cues": name, "auroc_unmatched": C.auroc(1 - C.predict_true(C.fit_logistic(val, cols), test), wrong)})
    full = C.fit_logistic(val, C.SETS["field geometry"])
    rows.append({"cues": "all cues (field geometry)", "auroc_unmatched": C.auroc(1 - C.predict_true(full, test), wrong)})
    return pd.DataFrame(rows)


def calibration(val, test, bins=15):
    y = test["is_true"].to_numpy(float)
    scores = {"constant (validation match rate)": np.full(len(y), val["is_true"].mean())}
    for name in ("vote peak only", "field geometry"):
        scores[name] = C.predict_true(C.fit_logistic(val, C.SETS[name]), test)
    rows = []
    for name, p in scores.items():
        which = np.minimum((p * bins).astype(int), bins - 1)
        ece = sum((which == b).sum() * abs(p[which == b].mean() - y[which == b].mean())
                  for b in range(bins) if (which == b).any()) / len(p)
        rows.append({"score": name, "ECE": float(ece), "Brier": float(np.mean((p - y) ** 2))})
    p = scores["field geometry"]
    edges = [0, .1, .3, .5, .7, .9, 1.0001]
    table = [{"from": lo, "to": min(hi, 1), "n": int(((p >= lo) & (p < hi)).sum()),
              "mean_P": float(p[(p >= lo) & (p < hi)].mean()), "share_matched": float(y[(p >= lo) & (p < hi)].mean())}
             for lo, hi in zip(edges[:-1], edges[1:]) if ((p >= lo) & (p < hi)).any()]
    return pd.DataFrame(rows), pd.DataFrame(table)


def leave_one_out_threshold(val, val_gt, test, test_gt, radius, gated):
    """Threshold from in-sample validation predictions (paper) and from leave-one-animal-out predictions.
    (DSB2018 has no animals: the left-out unit is the image.)"""
    full = C.fit_logistic(val, C.SETS["field geometry"])
    oof = np.zeros(len(val))
    for unit in val["animal"].unique():
        held = (val["animal"] == unit).to_numpy()
        oof[held] = C.predict_true(C.fit_logistic(val[~held], C.SETS["field geometry"]), val[held])
    p = C.predict_true(full, test)
    rows = []
    for kind, pv in (("in-sample", C.predict_true(full, val)), ("leave-one-out", oof)):
        gate_v = val["paper_keep"].to_numpy(bool) if gated else np.ones(len(val), bool)
        gate_t = test["paper_keep"].to_numpy(bool) if gated else np.ones(len(test), bool)
        table = pd.DataFrame([{"t": t, **C.mean_scores(C.per_image(val, val_gt, (pv >= t) & gate_v, radius))}
                              for t in GRID])
        t = float(table.loc[table["F1"].idxmax() if gated else table["MAPE_%"].idxmin(), "t"])
        rows.append({"predictions": kind, "threshold": t,
                     **C.mean_scores(C.per_image(test, test_gt, (p >= t) & gate_t, radius))})
    return pd.DataFrame(rows)


def by_region(test, models, B=1000):
    """RGC only. AUROC for unmatched detections within each retinal region (Table IV)."""
    region = test["sample_id"].str.split("-").str[2]          # sample ids read <animal>-<eye>-<region>-<corner>
    rows = []
    for key, name in (("C", "Central"), ("M", "Middle"), ("P", "Peripheral"), (None, "All")):
        part = test if key is None else test[region == key].reset_index(drop=True)
        t = C.ranking_table(part, {n: models[n] for n in ("vote peak only", "field geometry")}, B=B).set_index("score")
        ours = t.loc["field geometry"]
        row = {"region": name, "unmatched_%": 100 * (1 - part["is_true"].mean()),
               "auroc_peak": t.loc["vote peak only", "auroc_false"], "auroc_ours": ours["auroc_false"],
               "gain": ours["auroc_minus_vote peak only"], "gain_lo": ours["diff_lo"], "gain_hi": ours["diff_hi"]}
        rows.append(row)
    return pd.DataFrame(rows)


def run(val, val_gt, test, test_gt, out, radius, gated, has_animals):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def save(table, name):
        table.to_csv(out / name, index=False)
        print(f"\n--- {name}\n{table.round(3).to_string(index=False)}")

    models, _ = C.fit_all(val)
    save(C.ranking_table(test, models), "auroc_vs_vote_peak.csv")
    save(C.ranking_table(test, models, baseline="peak + size + spacing"), "auroc_vs_peak_size_spacing.csv")
    review = C.review_curve(test, models, fractions=(0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5),
                            per="sample_id" if has_animals else None)
    save(review, "review_curve.csv")
    table, ci = filtering(val, val_gt, test, test_gt, models["field geometry"], radius, gated, has_animals)
    save(table, "filtering.csv")
    save(ci, "filtering_paired_ci.csv")
    save(cue_groups(val, test), "cue_groups.csv")
    if has_animals:
        wrong = ~test["is_true"].to_numpy(bool)
        rows = []
        for animal in sorted(test["animal"].unique()):
            k = (test["animal"] == animal).to_numpy()
            rows.append({"animal": animal, **{n: C.auroc(1 - C.predict_true(m, test[k]), wrong[k]) for n, m in models.items()}})
        save(pd.DataFrame(rows), "auroc_per_animal.csv")
        save(by_region(test, models), "by_region.csv")
    summary, bins = calibration(val, test)
    save(summary, "calibration.csv")
    save(bins, "calibration_bins.csv")
    save(leave_one_out_threshold(val, val_gt, test, test_gt, radius, gated), "threshold_leave_one_out.csv")
