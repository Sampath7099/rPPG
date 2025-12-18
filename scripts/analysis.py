"""The two measurements that need no GPU.

    python3 scripts/analysis.py            # writes results/classical.json, results/costs.json
    python3 scripts/analysis.py --check    # self-check only, no data needed
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from baselines import chrom_method, green_method, pos_method, rgb_signal_from_roi
from eval_harness import (aggregate_folds, compute_metrics, hr_from_signal,
                          ppg_sample_rate, subject_folds)
from frontend import DEFAULT_LAGS, lag_difference_bank, temporal_normalize
from physnet import PhysNet

DATA_GLOB = "data/**/*.npz"
FPS = 30.0
METHODS = (("GREEN", green_method), ("CHROM", chrom_method), ("POS", pos_method))


def subject_of(path: str) -> str:
    return re.sub(r"_w\d+\.npz$", "", os.path.basename(path))


def classical_baselines(paths, folds):
    """GREEN/CHROM/POS scored per fold, aggregated the same way the deep arms are."""
    per_fold = {n: [] for name, _ in METHODS for n in (name, name + "_3patch")}
    for f, (_, _, test_subjects) in enumerate(folds):
        test = [p for p in paths if subject_of(p) in set(test_subjects)]
        preds = {n: [] for name, _ in METHODS for n in (name, name + "_3patch")}
        gts = []
        for p in test:
            d = np.load(p)
            rois = d["rois"]                                     # (3, T, 32, 32, 3)
            ppg_fps = ppg_sample_rate(len(d["ppg"]), rois.shape[1], FPS)
            gts.append(hr_from_signal(d["ppg"], ppg_fps))
            # forehead alone is what the deep grid ate; the 3-patch mean is the
            # fair bar once the deep model is allowed all three patches too.
            rgb1 = rgb_signal_from_roi(rois[0])
            rgb3 = np.mean([rgb_signal_from_roi(rois[i]) for i in range(3)], axis=0)
            for name, fn in METHODS:
                preds[name].append(hr_from_signal(fn(rgb1, FPS), FPS))
                preds[name + "_3patch"].append(hr_from_signal(fn(rgb3, FPS), FPS))
        for name in per_fold:
            per_fold[name].append(compute_metrics(preds[name], gts))
        print(f"  fold {f}: {len(test)} windows  " +
              "  ".join(f"{n} {per_fold[n][-1]['MAE']:.2f}" for n in per_fold))

    out = {}
    for name, fold_metrics in per_fold.items():
        agg = aggregate_folds(fold_metrics, "MAE")
        out[name] = {
            "MAE": agg["mean"], "SD_across_folds": agg["sd"], "folds": agg["folds"],
            "null_MAE": agg["null_mean"], "beats_null": agg["beats_null"],
            "Pearson_r": float(np.mean([m["Pearson_r"] for m in fold_metrics])),
            "RMSE": float(np.mean([m["RMSE"] for m in fold_metrics])),
            "BA_bias": float(np.mean([m["BA_bias"] for m in fold_metrics])),
            "BA_loa_upper": float(np.mean([m["BA_loa_upper"] for m in fold_metrics])),
        }
    return out


def _featurize(roi, mode):
    """Byte-identical to the grid's featurize, so the timings below are the real ones."""
    if mode == "raw":
        x = roi.astype(np.float32) / 255.0
    elif mode == "tn":
        x = temporal_normalize(roi)
    elif mode == "bank":
        x = lag_difference_bank(roi.astype(np.float32) / 255.0, axis=0)
    elif mode == "tnbank":
        x = lag_difference_bank(temporal_normalize(roi), axis=0)
    else:
        raise ValueError(mode)
    return np.transpose(x, (3, 0, 1, 2)).astype(np.float32)


def cost_table(repeats: int = 30, window=(160, 32, 32, 3)):
    """Preprocessing cost, input bandwidth and parameter count per input route."""
    rng = np.random.default_rng(0)
    roi = rng.integers(0, 255, window, dtype=np.uint8)
    n_ch = {"raw": 3, "tn": 3, "bank": 3 * len(DEFAULT_LAGS), "tnbank": 3 * len(DEFAULT_LAGS)}

    out = {}
    for mode, ch in n_ch.items():
        _featurize(roi, mode)                                    # warm up
        t0 = time.perf_counter()
        for _ in range(repeats):
            x = _featurize(roi, mode)
        ms = (time.perf_counter() - t0) / repeats * 1000
        params = sum(p.numel() for p in PhysNet(in_ch=ch, dilations=(1, 1, 1, 1)).parameters())
        out[mode] = {"in_channels": ch, "preprocess_ms_per_window": ms,
                     "input_bytes_per_window": int(x.nbytes), "params": params}

    base = out["raw"]
    for mode, v in out.items():
        v["preprocess_x_vs_raw"] = v["preprocess_ms_per_window"] / base["preprocess_ms_per_window"]
        v["bandwidth_x_vs_raw"] = v["input_bytes_per_window"] / base["input_bytes_per_window"]
        v["params_delta_vs_raw"] = v["params"] - base["params"]
    # dilation is the whole point: it buys temporal reach for exactly nothing
    out["_dilation_is_free"] = {
        str(d): sum(p.numel() for p in PhysNet(in_ch=3, dilations=d).parameters())
        for d in [(1, 1, 1, 1), (1, 2, 3, 4), (1, 2, 4, 8)]}
    return out


def _self_check():
    costs = cost_table(repeats=3, window=(64, 16, 16, 3))
    assert costs["bank"]["in_channels"] == 3 * len(DEFAULT_LAGS)
    assert costs["bank"]["bandwidth_x_vs_raw"] == len(DEFAULT_LAGS), "bank must be 4x the raw input"
    assert costs["tn"]["params_delta_vs_raw"] == 0, "temporal_normalize must not change the model"
    assert costs["bank"]["params_delta_vs_raw"] > 0, "12 channels cannot enter a 3-channel conv free"
    # the claim the whole study rests on: dilation costs zero parameters
    free = costs["_dilation_is_free"]
    assert len(set(free.values())) == 1, f"dilation changed the parameter count: {free}"
    # folds: every subject tested exactly once, no subject in two splits of one fold
    subs = [f"s{i:02d}" for i in range(50)]
    folds = subject_folds(subs, k=5, seed=0)
    tested = [s for _, _, te in folds for s in te]
    assert sorted(tested) == sorted(subs), "every subject must be tested exactly once"
    for tr, va, te in folds:
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    # and they must be deterministic, or the classical rows would not match the deep ones
    assert subject_folds(subs[::-1], k=5, seed=0) == folds, "folds must not depend on input order"
    print("analysis.py self-check OK")


if __name__ == "__main__":
    if "--check" in sys.argv:
        _self_check()
        sys.exit(0)
    _self_check()

    paths = sorted(glob.glob(DATA_GLOB, recursive=True))
    assert paths, f"no windows under {DATA_GLOB} -- unzip the processed data into data/ first"
    subjects = sorted({subject_of(p) for p in paths})
    folds = subject_folds(subjects, k=5, seed=0)
    print(f"\n{len(paths)} windows, {len(subjects)} subjects, {len(folds)} folds "
          f"(test sizes {[len(t) for _, _, t in folds]})\n")

    os.makedirs("results", exist_ok=True)
    print("classical baselines, same folds as the deep grid:")
    classical = classical_baselines(paths, folds)
    json.dump(classical, open("results/classical.json", "w"), indent=1)

    costs = cost_table()
    json.dump(costs, open("results/costs.json", "w"), indent=1)

    print(f"\n{'method':8s} {'MAE':>6} {'SD':>5} {'r':>5} {'null':>6}  beats null")
    for name, m in classical.items():
        print(f"{name:8s} {m['MAE']:6.2f} {m['SD_across_folds']:5.2f} "
              f"{m['Pearson_r']:5.2f} {m['null_MAE']:6.2f}  {m['beats_null']}")

    print(f"\n{'route':8s} {'ch':>3} {'preprocess':>12} {'vs raw':>7} {'input':>9} {'params':>9}")
    for mode in ("raw", "tn", "bank", "tnbank"):
        v = costs[mode]
        print(f"{mode:8s} {v['in_channels']:3d} {v['preprocess_ms_per_window']:9.2f} ms "
              f"{v['preprocess_x_vs_raw']:6.1f}x {v['input_bytes_per_window']/1e6:7.1f} MB "
              f"{v['params']:9,d}")
    print(f"\ndilation at zero cost: {costs['_dilation_is_free']}")
    print("\nwrote results/classical.json and results/costs.json")
