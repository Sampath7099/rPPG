"""Adversarial validation: try to break the result, and put a number on efficiency.

    python3 scripts/validate.py           # efficiency now, accuracy if predictions exist
    python3 scripts/validate.py --check   # self-check only
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch

from frontend import lag_difference_bank, temporal_normalize
from physnet import PhysNet
from train import count_macs

FPS, T, PATCH = 30.0, 160, 32
WINDOW_SECONDS = T / FPS

# the configurations the write-up compares, and what each costs to run
CONFIGS = {
    "narrow          1 patch": dict(patches=1, tn=False, bank=False, dil=(1, 1, 1, 1)),
    "clean+wide-free 1 patch": dict(patches=1, tn=True,  bank=False, dil=(1, 2, 3, 4)),
    "clean+wide-free 3 patch": dict(patches=3, tn=True,  bank=False, dil=(1, 2, 3, 4)),
    "clean+wide-PAID 1 patch": dict(patches=1, tn=True,  bank=True,  dil=(1, 1, 1, 1)),
    "SEPARABLE        1 patch": dict(patches=1, tn=True, bank=False, dil=(1, 2, 3, 4), sep=True),
    "SEPARABLE        3 patch": dict(patches=3, tn=True, bank=False, dil=(1, 2, 3, 4), sep=True),
}


def _channels(cfg):
    return 3 * cfg["patches"] * (4 if cfg["bank"] else 1)


def _build(cfg):
    return PhysNet(in_ch=_channels(cfg), dilations=cfg["dil"],
                   separable=cfg.get("sep", False)).eval()


def macs_per_window(in_ch: int) -> int:
    """Multiply-accumulates for one dense forward pass, by hand."""
    total, cin, s = 0, in_ch, PATCH
    for cout in (32, 64, 64, 64):
        total += cin * cout * 27 * T * s * s
        cin, s = cout, s // 2
    return total


def _preprocess_once(rois, cfg):
    out = []
    for i in range(cfg["patches"]):
        x = temporal_normalize(rois[i]) if cfg["tn"] else rois[i].astype(np.float32) / 255.0
        if cfg["bank"]:
            x = lag_difference_bank(x, axis=0)
        out.append(np.transpose(x, (3, 0, 1, 2)))
    return np.concatenate(out, axis=0).astype(np.float32)


def efficiency(repeats: int = 20):
    rng = np.random.default_rng(0)
    rois = rng.integers(0, 255, (3, T, PATCH, PATCH, 3), dtype=np.uint8)
    torch.set_num_threads(os.cpu_count() or 4)

    # Warm up every config once before timing: otherwise whichever runs first absorbs
    # torch's one-off kernel selection and looks several times slower.
    for cfg in CONFIGS.values():
        m = _build(cfg)
        xw = torch.from_numpy(_preprocess_once(rois, cfg))[None]
        with torch.no_grad():
            for _ in range(3):
                m(xw)

    out = {}
    for name, cfg in CONFIGS.items():
        ch = _channels(cfg)
        model = _build(cfg)

        # median of individually timed runs
        def _time(fn, warmup=5):
            for _ in range(warmup):
                fn()
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts)) * 1000

        pre_ms = _time(lambda: _preprocess_once(rois, cfg))
        x = _preprocess_once(rois, cfg)
        xt = torch.from_numpy(x)[None]
        with torch.no_grad():
            inf_ms = _time(lambda: model(xt))

        # peak activation memory for one window, forward only: the largest single
        # feature map the encoder holds. Dominates parameter memory by ~1000x here,
        # which is why "small model" is a misleading way to talk about 3D CNNs.
        acts, cin, s = [int(x.nbytes)], ch, PATCH
        for cout in (32, 64, 64, 64):
            acts.append(cout * T * s * s * 4)
            cin, s = cout, s // 2
        total_ms = pre_ms + inf_ms
        out[name] = {
            "in_channels": ch,
            "params": sum(p.numel() for p in model.parameters()),
            "gmacs_per_window": count_macs(model, (1, ch, T, PATCH, PATCH)) / 1e9,
            "preprocess_ms": pre_ms,
            "inference_ms_cpu": inf_ms,
            "latency_ms": total_ms,
            "input_bytes": int(x.nbytes),
            "peak_activation_mb": max(acts) / 1e6,
            # deployment number: a window covers 5.33s of video, so one stream
            # needs one window processed every 5.33s. How many beds can one CPU hold?
            "realtime_streams_per_cpu": WINDOW_SECONDS / (total_ms / 1000),
        }

    # Timing sanity check: ms per GMAC should be roughly constant within an architecture
    # family (dense and separable differ genuinely, so they are checked separately).
    for fam in (False, True):
        g = [out[n]["inference_ms_cpu"] / out[n]["gmacs_per_window"]
             for n, c in CONFIGS.items() if c.get("sep", False) == fam]
        assert max(g) / min(g) < 3.0, (
            f"{'separable' if fam else 'dense'} timings not converged, "
            f"ms/GMAC = {[round(x, 1) for x in g]} -- within one architecture family "
            "this ratio should be near-constant, so a >3x spread is the warm-up bug "
            "resurfacing, not a real difference.")

    ref = out["clean+wide-PAID 1 patch"]                             # the old best
    for v in out.values():
        v["latency_x_vs_paid"] = ref["latency_ms"] / v["latency_ms"]
        v["bandwidth_x_vs_paid"] = ref["input_bytes"] / v["input_bytes"]
    return out


# --------------------------------------------------------------------------
# accuracy validation, from saved per-window predictions
# --------------------------------------------------------------------------
def per_subject_mae(preds, gts, subjects):
    """Aggregate per subject before averaging -- the decision that
    compute_metrics never implemented. Returns {subject: MAE}.
    """
    err = {}
    for p, g, s in zip(preds, gts, subjects):
        if np.isfinite(p) and np.isfinite(g) and g != 0:
            err.setdefault(s, []).append(abs(p - g))
    return {s: float(np.mean(e)) for s, e in err.items()}


def bootstrap_ci(values, n_boot=10000, seed=0):
    """CI over subjects, resampled with replacement. Assumes no normality, which a
    5-point t-test very much does.
    """
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_over_subjects(a, b, n_boot=10000, seed=0):
    """a, b: {subject: MAE}. Paired bootstrap on the per-subject difference."""
    shared = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in shared])
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"n_subjects": len(shared), "mean_diff": float(d.mean()),
            "ci_lo": lo, "ci_hi": hi, "b_wins": hi < 0, "a_wins": lo > 0,
            "win_rate": float((d < 0).mean())}


def agreement(preds, gts):
    """Bland-Altman plus the tail statistics a monitoring product is judged on."""
    p, g = np.asarray(preds, float), np.asarray(gts, float)
    ok = np.isfinite(p) & np.isfinite(g) & (g != 0)
    p, g = p[ok], g[ok]
    d = p - g
    return {"bias": float(d.mean()), "loa_lower": float(d.mean() - 1.96 * d.std(ddof=1)),
            "loa_upper": float(d.mean() + 1.96 * d.std(ddof=1)),
            "within_2bpm": float((np.abs(d) <= 2).mean()),
            "within_5bpm": float((np.abs(d) <= 5).mean()),
            "corr_error_vs_hr": float(np.corrcoef(g, d)[0, 1])}


def _pooled(runs):
    """Concatenate per-window preds/gts/subjects over a set of fold runs."""
    p, g, s = [], [], []
    for r in runs:
        p += r["preds"]; g += r["gts"]; s += r["subjects"]
    return p, g, s


def accuracy_report(main_path="results/val_main.json",
                    abl_path="results/val_ablation.json",
                    out_path="results/accuracy.json"):
    """Everything MAE hides, from the saved per-window predictions. Each subject is in
    exactly one test fold, so one seed's 5 folds give one prediction set over all 50.
    """
    main = json.load(open(main_path))
    abl = json.load(open(abl_path)) if os.path.exists(abl_path) else {}
    arm = "clean+wide-free"
    seeds = sorted({v["seed"] for v in main.values()})
    per_seed = {s: per_subject_mae(*_pooled(v for v in main.values() if v["seed"] == s))
                for s in seeds}
    subjects = sorted(per_seed[seeds[0]])
    ours = {s: float(np.mean([per_seed[k][s] for k in seeds])) for s in subjects}

    print("\n" + "=" * 100)
    print(f"ACCURACY  ({arm}, {len(subjects)} subjects, per-subject MAE averaged over "
          f"{len(seeds)} seeds)")
    print("=" * 100)
    v = np.array(list(ours.values()))
    lo, hi = bootstrap_ci(v)
    print(f"per-subject MAE   mean {v.mean():.3f}  95% bootstrap CI [{lo:.3f}, {hi:.3f}]  "
          f"median {np.median(v):.3f}")
    for s in seeds:
        print(f"  seed {s}: {np.mean(list(per_seed[s].values())):.3f}")
    worst = sorted(ours.items(), key=lambda x: -x[1])
    print(f"worst subjects    " + ", ".join(f"{k} {e:.2f}" for k, e in worst[:5]))
    print(f"subjects > 5 bpm  {sum(e > 5 for e in v)}/{len(v)}    "
          f"> 3 bpm  {sum(e > 3 for e in v)}/{len(v)}")

    ag = agreement(*_pooled(main.values())[:2])
    print(f"Bland-Altman      bias {ag['bias']:+.2f}  LoA [{ag['loa_lower']:.2f}, "
          f"{ag['loa_upper']:.2f}] bpm   (all windows, all seeds)")
    print(f"windows within    2 bpm {ag['within_2bpm']:.1%}   5 bpm {ag['within_5bpm']:.1%}")
    print(f"error vs true HR  r = {ag['corr_error_vs_hr']:+.3f}   "
          f"(strongly negative = regresses to the population mean)")

    report = {"arm": arm, "seeds": seeds, "per_subject": ours,
              "mean": float(v.mean()), "ci": [lo, hi], "worst": worst[:5],
              "agreement": ag, "paired_vs_ours": {}}
    other_arms = sorted({k.split("|")[0] for k in abl})
    if other_arms:
        print("\npaired over SUBJECTS, seed 0, vs ours (diff = ours - arm, negative = ours better; "
              "CI excludes 0 -> a real difference)")
        ours0 = per_seed[0]
        for a in other_arms:
            theirs = per_subject_mae(*_pooled(v for k, v in abl.items()
                                              if k.startswith(a + "|seed0|")))
            r = paired_over_subjects(theirs, ours0)
            verdict = "ours WINS" if r["b_wins"] else ("ours LOSES" if r["a_wins"] else "TIE")
            print(f"  {a:18s} {r['mean_diff']:+.3f}  CI [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]"
                  f"  n={r['n_subjects']}  ours better on {r['win_rate']:.0%}  {verdict}")
            report["paired_vs_ours"][a] = r
    json.dump(report, open(out_path, "w"), indent=1)
    print(f"\nwrote {out_path}")
    return report


def _self_check():
    # per-window pooling over fold runs must keep preds, gts and subjects aligned
    p, g, s = _pooled([{"preds": [1], "gts": [2], "subjects": ["a"]},
                       {"preds": [3], "gts": [4], "subjects": ["b"]}])
    assert (p, g, s) == ([1, 3], [2, 4], ["a", "b"])

    eff = efficiency(repeats=2)
    free = eff["clean+wide-free 1 patch"]
    paid = eff["clean+wide-PAID 1 patch"]
    assert free["in_channels"] == 3 and paid["in_channels"] == 12
    assert paid["input_bytes"] == 4 * free["input_bytes"], "bank must be 4x the input"
    assert free["params"] < paid["params"], "the free route must not cost more parameters"
    assert eff["narrow          1 patch"]["params"] == free["params"], "dilation must be free"
    # all four configs are within 4.1-5.4 GMAC, so inference times must be within
    # ~2x of each other. A bigger spread means the benchmark is measuring warm-up.
    inf = [v["inference_ms_cpu"] for v in eff.values()]
    assert max(inf) / min(inf) < 3.0, f"inference timings not converged: {inf}"

    # per-subject aggregation must not equal pooling when window counts differ
    preds = [10.0, 10.0, 10.0, 20.0]           # subject A has 3 windows, B has 1
    gts = [10.0, 10.0, 10.0, 10.0]
    subs = ["A", "A", "A", "B"]
    ps = per_subject_mae(preds, gts, subs)
    assert ps == {"A": 0.0, "B": 10.0}
    pooled = np.mean([abs(p - g) for p, g in zip(preds, gts)])
    assert abs(np.mean(list(ps.values())) - 5.0) < 1e-9 and abs(pooled - 2.5) < 1e-9, \
        "per-subject and pooled must differ when window counts are unequal"

    # a paired bootstrap must find a difference that is there, and not one that is not
    a = {f"s{i}": 3.0 for i in range(30)}
    b = {f"s{i}": 2.0 for i in range(30)}
    assert paired_over_subjects(a, b)["b_wins"], "should detect a real 1.0 gap"
    rng = np.random.default_rng(0)
    noise_a = {f"s{i}": float(rng.normal(3, 1)) for i in range(30)}
    noise_b = {f"s{i}": float(rng.normal(3, 1)) for i in range(30)}
    r = paired_over_subjects(noise_a, noise_b)
    assert not (r["b_wins"] or r["a_wins"]), "should not call a difference between equals"

    ag = agreement([10, 12, 14], [10, 10, 10])
    assert abs(ag["bias"] - 2.0) < 1e-9 and ag["within_5bpm"] == 1.0
    print("validate.py self-check OK")


if __name__ == "__main__":
    if "--check" in sys.argv:
        _self_check()
        sys.exit(0)
    _self_check()

    eff = efficiency()
    os.makedirs("results", exist_ok=True)
    json.dump(eff, open("results/efficiency.json", "w"), indent=1)

    print("\n" + "=" * 100)
    print("EFFICIENCY  (one 5.33s window, 8-core CPU, batch 1)")
    print("=" * 100)
    print(f"{'config':25s} {'ch':>3} {'params':>9} {'GMAC':>6} {'prep':>7} {'infer':>7} "
          f"{'total':>7} {'act.MB':>7} {'streams/cpu':>11} {'vs paid':>8}")
    for name, v in eff.items():
        print(f"{name:25s} {v['in_channels']:3d} {v['params']:9,d} {v['gmacs_per_window']:6.2f} "
              f"{v['preprocess_ms']:6.1f}m {v['inference_ms_cpu']:6.1f}m {v['latency_ms']:6.1f}m "
              f"{v['peak_activation_mb']:7.1f} {v['realtime_streams_per_cpu']:11.0f} "
              f"{v['latency_x_vs_paid']:7.2f}x")
    print("\nstreams/cpu = concurrent real-time camera feeds one 8-core CPU sustains,")
    print("              i.e. how many ICU beds per box. No GPU involved.")

    pred_files = sorted(glob.glob("results/val_main.json"))
    if not pred_files:
        print("\n" + "=" * 100)
        print("ACCURACY VALIDATION: waiting on results/val_main.json")
        print("Run the Kaggle validation notebook -- it saves per-window predictions,")
        print("multiple seeds, and the shortcut tests. Everything above needed no model;")
        print("everything below needs the model's actual outputs.")
        print("=" * 100)
        sys.exit(0)
    accuracy_report()
