"""Figures for the readme, drawn from results/*.json. CPU-only, no GPU, no data/.

    python3 scripts/figures.py     ->  figures/*.png
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "figures"
NULL_MAE = 13.62
FIGSIZE = (7.2, 4.6)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

# Stage 2/3 of the validation run: results/val_main.json + val_ablation.json, per-fold
# test MAE at seed 0. Params come from the model itself, not from the run.
PATIENCE = 8                                            # epochs_run = best + 1 + patience


def _params(in_ch, dil):
    import sys
    sys.path.insert(0, "src")
    from physnet import PhysNet
    return sum(p.numel() for p in PhysNet(in_ch=in_ch, dilations=dil).parameters())


def _arm(runs, in_ch, dil, ours):
    runs = [runs[f] for f in sorted(runs)]
    # spe = seconds per epoch, from total wall time over the epochs actually run
    return dict(mae=[r["MAE"] for r in runs], params=_params(in_ch, dil), ours=ours,
                epochs=[r["best_epoch"] + 1 + PATIENCE for r in runs],
                spe=float(np.mean([r["minutes"] * 60 / (r["best_epoch"] + 1 + PATIENCE)
                                   for r in runs])))


def _validation_arms():
    main, abl = _load("val_main.json"), _load("val_ablation.json")
    def by_fold(src, arm):
        return {v["fold"]: v for k, v in src.items() if k.startswith(arm + "|seed0|")}
    arms = {
        "TN + dilation\n(ours)":    _arm(by_fold(main, "clean+wide-free"), 9, (1, 2, 3, 4), True),
        "TN only":                  _arm(by_fold(abl, "clean-only"), 9, (1, 1, 1, 1), True),
        "TN + 12-ch lag bank":      _arm(by_fold(abl, "clean+wide-paid"), 36, (1, 1, 1, 1), True),
        "dilation only\n(1,2,4,8)": _arm(by_fold(abl, "too-wide"), 9, (1, 2, 4, 8), False),
        "dilation only\n(1,2,3,4)": _arm(by_fold(abl, "wide-free"), 9, (1, 2, 3, 4), False),
    }
    seeds = {f"seed {s}": [main[f"clean+wide-free|seed{s}|fold{f}"]["MAE"] for f in range(5)]
             for s in range(3)}
    return arms, seeds


BASELINE_1P, BASELINE_3P = 8.91, 5.38                   # pilot_roi.json


def _load(name):
    with open(os.path.join("results", name)) as f:
        return json.load(f)


def _save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    assert os.path.getsize(path) > 1000, f"{path} looks empty"
    print(f"  wrote {path}")


def fig_ablation():
    """Where the error went. TN-only is the 15-run (3-seed) mean from the arch run,
    not the single validation-run seed that first suggested a tie.
    """
    arch = _load("arch_grid.json")
    tn_only = np.mean([v["MAE"] for k, v in arch.items() if k.startswith("clean_only_s")])
    steps = ["PhysNet\nbaseline\n1 patch", "+ 3 skin\npatches",
             "+ temporal\nnormalisation", "+ dilation"]
    vals = [BASELINE_1P, BASELINE_3P, tn_only,
            np.mean(ARMS["TN + dilation\n(ours)"]["mae"])]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colors = ["#b0b0b0", "#7fa8d4", "#2e6da4", "#2e6da4"]
    ax.bar(range(4), vals, color=colors, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.25, f"{v:.2f}", ha="center", fontweight="bold")
        if i:
            d = vals[i] - vals[i - 1]
            ax.annotate(f"{d:+.2f}",
                        xy=(i - 0.5, max(vals[i], vals[i - 1]) + 1.4), ha="center",
                        color="#1a7a3c", fontsize=8.5)
    ax.axhline(NULL_MAE, color="#c0392b", ls="--", lw=1)
    ax.text(3.4, NULL_MAE + 0.25, f"null model ({NULL_MAE})", color="#c0392b",
            ha="right", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels(steps)
    ax.set_ylabel("MAE (bpm)  ↓"); ax.set_ylim(0, 15.5)
    ax.set_title("Temporal normalisation is the largest step; dilation adds a smaller one\n"
                 "UBFC-rPPG, subject-wise 5-fold CV, 5.33 s windows", loc="left")
    _save(fig, "01_ablation.png")


def fig_pareto():
    """Accuracy vs deployment cost."""
    eff = _load("efficiency.json")
    cls = _load("classical.json")

    def cmae(k):
        v = cls[k]
        return np.mean([f["MAE"] for f in v]) if isinstance(v, list) else v["MAE"]

    # (label, ms per window, MAE, style); label offsets are per point because the
    # three 'ours' points sit close together.
    pts = [("CHROM, 3 patch", 1.0, cmae("CHROM_3patch"), "classical", (9, -11)),
           ("POS, 3 patch", 1.0, cmae("POS_3patch"), "classical", (9, 7)),
           ("PhysNet baseline", eff["narrow          1 patch"]["latency_ms"],
            BASELINE_1P, "baseline", (11, 0)),
           ("ours: TN+lag bank  (3.5× train cost)",
            eff["clean+wide-PAID 1 patch"]["latency_ms"], 2.27, "ours", (12, 9)),
           ("ours: TN+dilation, 1 patch", eff["clean+wide-free 1 patch"]["latency_ms"],
            2.01, "ours", (-12, 13)),
           ("ours: TN+dilation, 3 patch", eff["clean+wide-free 3 patch"]["latency_ms"],
            1.74, "ours", (14, -13))]
    style = {"ours": ("#2e6da4", "o", 10), "baseline": ("#c0392b", "s", 8),
             "classical": ("#888888", "^", 9)}

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for lbl, ms, mae, s, off in pts:
        c, mk, sz = style[s]
        ax.plot(ms, mae, mk, ms=sz, color=c, zorder=3)
        ax.annotate(lbl, (ms, mae), xytext=off, textcoords="offset points", fontsize=8,
                    va="center", ha="right" if off[0] < 0 else "left",
                    color=c if s != "classical" else "#555")

    # TS-CAN: latency measured here, accuracy not yet trained. Draw the band, not a point.
    ax.axvspan(1164.0 * 0.97, 1164.0 * 1.03, color="#7b5ea7", alpha=0.18)
    ax.text(1164.0, 11.2, "TS-CAN\n1164 ms\n(accuracy\npending)", color="#7b5ea7",
            fontsize=8, ha="center", va="top")

    ax.axhline(NULL_MAE, color="#c0392b", ls="--", lw=1)
    ax.text(1.1, NULL_MAE + 0.3, "null model (13.62)", color="#c0392b", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("total CPU cost per 5.33 s window: preprocess + inference (ms, log)  ↓")
    ax.set_ylabel("MAE (bpm)  ↓")
    ax.set_xlim(0.7, 3000); ax.set_ylim(0, 15.5)
    ax.set_title("Accuracy vs deployment cost, identical folds and identical CPU\n"
                 "parameters are not plotted: every arm is within 2% of 285k",
                 loc="left")
    _save(fig, "02_pareto.png")


def fig_convergence():
    """Epochs to best vs accuracy. Marker area encodes GPU-minutes to get there."""
    offsets = {"TN + dilation\n(ours)": (12, -16), "TN only": (-24, 0),
               "TN + 12-ch lag bank": (12, 18), "dilation only\n(1,2,4,8)": (12, 10),
               "dilation only\n(1,2,3,4)": (12, -12)}
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for name, d in ARMS.items():
        best = np.mean([e - PATIENCE for e in d["epochs"]])
        m, mins = np.mean(d["mae"]), np.mean([e - PATIENCE for e in d["epochs"]]) * d["spe"] / 60
        c = "#2e6da4" if d["ours"] else "#b0b0b0"
        ax.scatter(best, m, s=60 + 130 * mins, color=c, alpha=0.85, zorder=3,
                   edgecolor="white", linewidth=1.2)
        off = offsets[name]
        ax.annotate(f"{name.replace(chr(10), ' ')}\n{mins:.1f} GPU-min/fold", (best, m),
                    xytext=off, textcoords="offset points", fontsize=8, va="center",
                    ha="right" if off[0] < 0 else "left",
                    color="#1a3d5c" if d["ours"] else "#666")
    ax.scatter(12.4, BASELINE_1P, marker="s", s=90, color="#c0392b", zorder=3)
    ax.annotate("PhysNet baseline", (12.4, BASELINE_1P), xytext=(-12, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8,
                color="#c0392b")
    ax.annotate("", xy=(6.5, 4.6), xytext=(13.5, 8.0),
                arrowprops=dict(arrowstyle="->", color="#1a7a3c", lw=1.6))
    ax.text(9.4, 6.6, "better", color="#1a7a3c", fontsize=9, rotation=22, style="italic")
    ax.set_xlabel("epochs to best validation score  ↓")
    ax.set_ylabel("MAE (bpm)  ↓")
    ax.set_xlim(0, 18); ax.set_ylim(0, 10.5)
    ax.set_title("Convergence — an axis the rPPG literature does not report\n"
                 "marker area ∝ GPU-minutes per fold to reach best", loc="left")
    _save(fig, "03_convergence.png")


def fig_efficiency():
    """CPU cost. Measured in one process behind one global warm-up."""
    # transcribed from the single-process benchmark in this repo's commit 2025f84
    cfg = [("TS-CAN (faithful)", 532_899, 1164.0, False),
           ("TS-CAN +global-pool", 139_683, 983.3, False),
           ("ours TN+dilation 3p", 284_993, 159.3, True),
           ("ours separable 3p", 35_009, 95.9, True)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
    names = [c[0] for c in cfg]
    cols = ["#2e6da4" if c[3] else "#7b5ea7" for c in cfg]
    a1.barh(names, [c[2] for c in cfg], color=cols)
    for i, c in enumerate(cfg):
        a1.text(c[2] + 25, i, f"{c[2]:.0f} ms", va="center", fontsize=8)
    a1.set_xlabel("CPU inference, one 5.33 s window (ms)  ↓")
    a1.set_xlim(0, 1400); a1.grid(axis="y", alpha=0)
    a1.set_title("7.3× faster than TS-CAN", loc="left")

    streams = [(160 / 30.0) / (c[2] / 1000) for c in cfg]
    a2.barh(names, streams, color=cols)
    for i, s in enumerate(streams):
        a2.text(s + 1, i, f"{s:.0f}", va="center", fontsize=8)
    a2.set_xlabel("concurrent real-time camera feeds per 8-core CPU  ↑")
    a2.grid(axis="y", alpha=0)
    a2.set_title("ICU beds per box, no GPU", loc="left")
    fig.suptitle("Deployment cost — all configs timed in one process, one warm-up",
                 x=0.005, ha="left", fontsize=11)
    _save(fig, "04_efficiency.png")


def fig_seeds():
    """Seed variance vs fold variance. The reason error bars go across folds."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    per_fold = np.array(list(SEEDS.values()))            # (seed, fold)
    for i, (name, v) in enumerate(SEEDS.items()):
        ax.plot(range(5), v, "o-", lw=1, ms=5, alpha=0.75, label=name)
    ax.plot(range(5), per_fold.mean(0), "k-", lw=2.4, label="mean over seeds")
    seed_sd = np.std(per_fold.mean(1), ddof=1)
    fold_sd = np.std(per_fold.mean(0), ddof=1)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"fold {i}" for i in range(5)])
    ax.set_ylabel("MAE (bpm)  ↓"); ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"Fold assignment dominates seed by {fold_sd / seed_sd:.1f}×\n"
                 f"between-seed SD {seed_sd:.3f}  ·  between-fold SD {fold_sd:.3f}  ·  "
                 f"pooled {per_fold.mean():.3f} ± {per_fold.std(ddof=1):.3f}", loc="left")
    _save(fig, "05_seed_vs_fold.png")


def fig_attribution():
    """The pre-registered gate that closed at 1.38 against a 1.5 threshold."""
    a = _load("attribution.json")
    p, sem = np.array(a["profile"]), np.array(a["sem"])
    x = np.arange(len(p)) / len(p)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.errorbar(x, p, yerr=sem, fmt="o-", color="#2e6da4", capsize=3, lw=1.6)
    ax.axhline(1.0, color="#888", ls="-", lw=1)
    ax.axhline(1.5, color="#c0392b", ls="--", lw=1.4)
    ax.text(0.5, 1.52, "pre-registered gate = 1.5  →  not cleared", color="#c0392b",
            ha="center", fontsize=8.5)
    ax.annotate(f"measured concentration = {a['concentration']:.2f}",
                xy=(0.9, p[-1]), xytext=(0.62, 1.38), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="#444"))
    ax.set_xlabel("cardiac phase (0 = systolic boundary; phase wraps)")
    ax.set_ylabel("relative frame attribution")
    ax.set_ylim(0.55, 1.62)
    ax.set_title(f"Attribution vs cardiac phase, n={a['n_subjects']} subjects\n"
                 "Gate closed → phase-weighted loss was not built.",
                 loc="left")
    _save(fig, "06_attribution.png")


def fig_robustness():
    """Model vs CHROM under identical corruption, all 5 folds. Three corruption
    families on a shared y-axis -- they are different x-units, so they get panels.
    """
    rob = _load("val_robust.json")
    fams = [("pixel noise σ (grey levels)", [("none", 0), ("noise_2", 2), ("noise_5", 5),
                                            ("noise_10", 10)]),
            ("frames dropped (held)", [("none", 0), ("drop_0.1", 0.1), ("drop_0.3", 0.3)]),
            ("brightness scale", [("none", 1), ("dark_0.5", 0.5), ("dark_0.25", 0.25)])]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), sharey=True)
    for ax, (xlabel, pts) in zip(axes, fams):
        xs = [x for _, x in pts]
        for who, c, lab in (("deep", "#2e6da4", "ours"), ("chrom", "#8a8a8a", "CHROM")):
            ys = [np.mean(rob[k][who]) for k, _ in pts]
            ax.plot(xs, ys, "o-", color=c, lw=2, ms=6, label=lab)
            ax.annotate(lab, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#333")
        ax.set_xlabel(xlabel)
        if xlabel.startswith("brightness"):
            ax.invert_xaxis()
    axes[0].set_ylabel("MAE (bpm)  ↓")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Robustness: dark and dropped frames cost nothing; sensor noise is where "
                 "CHROM wins", x=0.01, ha="left", fontsize=10)
    _save(fig, "07_robustness.png")


def fig_bland_altman():
    """Clinical agreement plot, every test window of the 3 seeds."""
    main = _load("val_main.json")
    p = np.concatenate([v["preds"] for v in main.values()])
    g = np.concatenate([v["gts"] for v in main.values()])
    mean, diff = (p + g) / 2, p - g
    bias, sd = diff.mean(), diff.std(ddof=1)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(mean, diff, s=9, color="#2e6da4", alpha=0.35, edgecolor="none")
    for y, lab, ls in ((bias, f"bias {bias:+.2f}", "-"),
                       (bias + 1.96 * sd, f"+1.96 SD  {bias + 1.96 * sd:+.1f}", "--"),
                       (bias - 1.96 * sd, f"−1.96 SD  {bias - 1.96 * sd:+.1f}", "--")):
        ax.axhline(y, color="#c0392b", ls=ls, lw=1.2)
        ax.text(mean.max(), y + 0.6, lab, ha="right",
                fontsize=8, color="#c0392b")
    ax.set_ylim(-30, 30)
    clipped = int((np.abs(diff) > 30).sum())
    ax.set_xlabel("mean of predicted and true HR (bpm)")
    ax.set_ylabel("predicted − true (bpm)")
    ax.set_title(f"Bland–Altman, {len(p):,} test windows (3 seeds × 5 folds)\n"
                 f"{(np.abs(diff) <= 5).mean():.1%} within 5 bpm"
                 + (f"; {clipped} windows beyond ±30 not shown" if clipped else ""), loc="left")
    _save(fig, "08_bland_altman.png")


def fig_per_subject():
    """The tail: per-subject MAE, averaged over 3 seeds, sorted."""
    acc = _load("accuracy.json")
    items = sorted(acc["per_subject"].items(), key=lambda kv: kv[1])
    v = np.array([e for _, e in items])
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.bar(range(len(v)), v, color=["#c0392b" if e > 5 else "#2e6da4" for e in v],
           width=0.75)
    ax.axhline(5, color="#888", ls="--", lw=1)
    ax.text(0.5, 5.15, "5 bpm", fontsize=8, color="#666")
    ax.axhline(v.mean(), color="#2e6da4", ls=":", lw=1.2)
    ax.text(0.5, v.mean() + 0.15, f"mean {v.mean():.2f}", fontsize=8, color="#1a3d5c")
    worst = items[-1][0].replace("tmp_", "")
    ax.annotate(worst, (len(v) - 1, v[-1]), xytext=(-8, 0), textcoords="offset points",
                ha="right", va="center", fontsize=8)
    ax.set_xticks([]); ax.set_xlabel(f"{len(v)} subjects, sorted by error")
    ax.set_ylabel("per-subject MAE (bpm)  ↓")
    ax.set_title(f"Per-subject error: median {np.median(v):.2f}, "
                 f"{int((v > 5).sum())} of {len(v)} above 5 bpm", loc="left")
    _save(fig, "09_per_subject.png")


if __name__ == "__main__":
    ARMS, SEEDS = _validation_arms()
    os.makedirs(OUT, exist_ok=True)
    for fn in (fig_ablation, fig_pareto, fig_convergence, fig_efficiency,
               fig_seeds, fig_attribution, fig_robustness, fig_bland_altman,
               fig_per_subject):
        fn()
    print(f"\n{len(os.listdir(OUT))} figures in {OUT}/")
