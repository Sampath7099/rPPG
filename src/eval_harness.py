"""HR extraction and accuracy metrics, shared by every baseline and model."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

HR_BAND_HZ = (0.7, 4.0)  # 42-240 bpm, standard rPPG range


def bandpass(signal: np.ndarray, fps: float, band=HR_BAND_HZ, order: int = 3) -> np.ndarray:
    nyq = fps / 2.0
    b, a = butter(order, [band[0] / nyq, band[1] / nyq], btype="band")
    return filtfilt(b, a, signal)


def hr_from_signal(signal: np.ndarray, fps: float, band=HR_BAND_HZ, pad: int = 8,
                   harmonic_check: bool = True, harmonic_ratio: float = 0.5) -> float:
    """FFT peak-picking: dominant frequency within band, in bpm."""
    signal = signal - signal.mean()
    n = len(signal) * pad
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)
    power = np.abs(np.fft.rfft(signal, n=n)) ** 2
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if not mask.any():
        return float("nan")
    fb, pb = freqs[mask], power[mask]
    peak_freq = fb[np.argmax(pb)]

    if harmonic_check:
        # PPG (and CHROM/POS output) often has a 2nd harmonic stronger than the fundamental;
        # a bare argmax would then report double the true heart rate.
        half = peak_freq / 2.0
        if half >= band[0]:
            near_half = np.abs(fb - half) <= max(fb[1] - fb[0], 0.05)
            if near_half.any() and pb[near_half].max() > harmonic_ratio * pb.max():
                peak_freq = fb[near_half][np.argmax(pb[near_half])]
    return peak_freq * 60.0


def constant_hr_mae(gt_hr: np.ndarray) -> float:
    """MAE of the null model: always predict the mean HR, ignoring the video."""
    gt_hr = np.asarray(gt_hr, dtype=float)
    return float(np.abs(gt_hr - gt_hr.mean()).mean())


def bland_altman(pred_hr: np.ndarray, gt_hr: np.ndarray) -> dict:
    """Bias and 95% limits of agreement -- the standard the clinical and rPPG
    literature actually reports, and which this project reported none of.
    """
    pred_hr, gt_hr = np.asarray(pred_hr, float), np.asarray(gt_hr, float)
    diff = pred_hr - gt_hr
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    return {"bias": bias, "sd": sd,
            "loa_lower": bias - 1.96 * sd, "loa_upper": bias + 1.96 * sd}


def snr_db(signal: np.ndarray, fps: float, hr_bpm: float, tol_hz: float = 0.1) -> float:
    """Ratio of spectral power near the HR freq (+ 2nd harmonic) to the rest, in dB."""
    signal = signal - signal.mean()
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fps)
    power = np.abs(np.fft.rfft(signal)) ** 2
    hr_hz = hr_bpm / 60.0
    # Tolerance must be at least one FFT bin wide, or short windows report pure noise.
    tol_hz = max(tol_hz, freqs[1] - freqs[0])
    signal_mask = (np.abs(freqs - hr_hz) <= tol_hz) | (np.abs(freqs - 2 * hr_hz) <= tol_hz)
    band_mask = (freqs >= HR_BAND_HZ[0]) & (freqs <= HR_BAND_HZ[1])
    signal_power = power[signal_mask & band_mask].sum()
    noise_power = power[band_mask & ~signal_mask].sum() + 1e-12
    return 10 * np.log10(signal_power / noise_power + 1e-12)


def ppg_sample_rate(ppg_len: int, n_frames: int, fps: float) -> float:
    """The saved PPG segment is sampled at the oximeter's own rate, not the
    video's fps -- but every saved window spans exactly n_frames/fps seconds
    by construction (preprocess.py's mask window is always that wide), so the
    ppg's true rate is recoverable from its length alone, no timestamps needed.
    """
    window_duration_s = n_frames / fps
    return ppg_len / window_duration_s


def resample_to_frame_grid(ppg: np.ndarray, n_frames: int, fps: float) -> np.ndarray:
    """Resample a PPG segment (native oximeter rate) onto the same n_frames-length,
    fps-spaced timeline the video frames / model output live on, via linear
    interpolation over the window's known fixed duration.
    """
    window_duration_s = n_frames / fps
    src_t = np.linspace(0, window_duration_s, len(ppg), endpoint=False)
    dst_t = np.linspace(0, window_duration_s, n_frames, endpoint=False)
    return np.interp(dst_t, src_t, ppg)


def subject_folds(subjects, k: int = 5, seed: int = 0, val_frac: float = 0.2):
    """Subject-wise k-fold CV. -> list of k (train, val, test) tuples of subject names."""
    subjects = sorted(set(subjects))
    n = len(subjects)
    if n < k + 1:
        raise ValueError(f"need at least k+1={k + 1} subjects for {k}-fold, got {n}")

    order = np.random.default_rng(seed).permutation(n)
    shuffled = [subjects[i] for i in order]
    test_folds = [shuffled[i::k] for i in range(k)]     # contiguous-in-shuffled-order

    folds = []
    for f in range(k):
        test = sorted(test_folds[f])
        rest = [s for s in shuffled if s not in set(test)]
        n_val = max(1, int(round(val_frac * len(rest))))
        val, train = sorted(rest[:n_val]), sorted(rest[n_val:])
        folds.append((train, val, test))
    return folds


def aggregate_folds(fold_metrics, key: str = "MAE") -> dict:
    """mean +/- SD of one metric across folds -- a between-subject error bar."""
    vals = np.array([m[key] for m in fold_metrics], dtype=float)
    nulls = np.array([m.get("null_MAE", np.nan) for m in fold_metrics], dtype=float)
    return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "folds": [float(v) for v in vals], "n_folds": len(vals),
            "null_mean": float(np.nanmean(nulls)),
            "beats_null": bool(vals.mean() < np.nanmean(nulls))}


def compute_metrics(pred_hr: np.ndarray, gt_hr: np.ndarray) -> dict:
    pred_hr, gt_hr = np.asarray(pred_hr, dtype=float), np.asarray(gt_hr, dtype=float)
    # drop NaNs (and count them) so one bad window can't turn every metric into NaN
    ok = np.isfinite(pred_hr) & np.isfinite(gt_hr) & (gt_hr != 0)
    n_dropped = int((~ok).sum())
    pred_hr, gt_hr = pred_hr[ok], gt_hr[ok]
    if len(pred_hr) == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "MAPE": float("nan"),
                "Pearson_r": float("nan"), "n": 0, "n_dropped": n_dropped}
    err = pred_hr - gt_hr
    mae = np.abs(err).mean()
    rmse = np.sqrt((err**2).mean())
    mape = (np.abs(err) / gt_hr).mean() * 100
    r = np.corrcoef(pred_hr, gt_hr)[0, 1] if len(pred_hr) > 1 else float("nan")
    out = {"MAE": mae, "RMSE": rmse, "MAPE": mape, "Pearson_r": r,
           "n": len(pred_hr), "n_dropped": n_dropped}
    out.update({f"BA_{k}": v for k, v in bland_altman(pred_hr, gt_hr).items()})
    out["null_MAE"] = constant_hr_mae(gt_hr)   # the row that must always be beaten
    return out


def _self_check():
    fps = 30.0
    duration_s = 10.0
    t = np.arange(0, duration_s, 1 / fps)
    true_bpm = 72.0
    signal = np.sin(2 * np.pi * (true_bpm / 60.0) * t) + 0.05 * np.random.default_rng(0).standard_normal(len(t))

    est_bpm = hr_from_signal(signal, fps)
    assert abs(est_bpm - true_bpm) < 2.0, (est_bpm, true_bpm)

    clean_snr = snr_db(np.sin(2 * np.pi * (true_bpm / 60.0) * t), fps, true_bpm)
    noisy_snr = snr_db(np.random.default_rng(1).standard_normal(len(t)), fps, true_bpm)
    assert clean_snr > noisy_snr + 10, (clean_snr, noisy_snr)

    # short windows: FFT bins wider than the default tolerance must still find the signal
    for n_frames in (60, 100, 160, 300):
        short_t = np.arange(n_frames) / fps
        perfect = np.sin(2 * np.pi * (true_bpm / 60.0) * short_t)
        s = snr_db(perfect, fps, true_bpm)
        assert s > 0, f"perfect sinusoid scored {s:.1f} dB at T={n_frames} -- bin/tolerance mismatch"

    m = compute_metrics(np.array([70, 80, 90]), np.array([72, 78, 91]))
    assert abs(m["MAE"] - (2 + 2 + 1) / 3) < 1e-9
    assert m["Pearson_r"] > 0.9

    # the saved PPG is at the oximeter's rate, not the video's; recover it from length
    video_fps = 30.0
    T = 160
    window_duration_s = T / video_fps  # 5.333s, fixed by construction
    true_ppg_rate = 65.0  # a plausible real oximeter rate, deliberately != video_fps
    n_ppg_samples = round(true_ppg_rate * window_duration_s)
    ppg_t = np.linspace(0, window_duration_s, n_ppg_samples, endpoint=False)
    ppg_true_bpm = 78.0
    ppg = np.sin(2 * np.pi * (ppg_true_bpm / 60.0) * ppg_t)

    recovered_rate = ppg_sample_rate(len(ppg), T, video_fps)
    assert abs(recovered_rate - true_ppg_rate) < 0.5, (recovered_rate, true_ppg_rate)

    # the old, wrong approach: treat ppg as if sampled at video_fps
    wrong_bpm = hr_from_signal(ppg, video_fps)
    # the fix: use the recovered true rate
    correct_bpm = hr_from_signal(ppg, recovered_rate)
    assert abs(correct_bpm - ppg_true_bpm) < 2.0, (correct_bpm, ppg_true_bpm)
    assert abs(wrong_bpm - ppg_true_bpm) > 5.0, "expected the old assumption to be visibly wrong here"

    # resampling onto the video's frame grid should also recover the right HR
    resampled = resample_to_frame_grid(ppg, T, video_fps)
    assert len(resampled) == T
    resampled_bpm = hr_from_signal(resampled, video_fps)
    assert abs(resampled_bpm - ppg_true_bpm) < 2.0, (resampled_bpm, ppg_true_bpm)

    # quantization floor: error on a perfect sinusoid comes only from FFT resolution
    rng = np.random.default_rng(0)
    t160 = np.arange(160) / 30.0
    bpms = rng.uniform(55, 110, 500)
    err_unpadded, err_padded = [], []
    for bpm in bpms:
        s = np.sin(2 * np.pi * (bpm / 60.0) * t160 + rng.uniform(0, 2 * np.pi))
        err_unpadded.append(hr_from_signal(s, 30.0, pad=1) - bpm)
        err_padded.append(hr_from_signal(s, 30.0) - bpm)
    mae_unpadded = np.abs(err_unpadded).mean()
    mae_padded = np.abs(err_padded).mean()
    bin_width_bpm = (30.0 / 160) * 60
    assert abs(bin_width_bpm - 11.25) < 0.01, bin_width_bpm
    assert mae_padded < 0.6, mae_padded
    assert mae_padded < mae_unpadded / 4, (mae_padded, mae_unpadded)

    # --- subject-wise k-fold CV -------------------------------------------
    subs = [f"subject{i}" for i in range(50)]
    folds = subject_folds(subs, k=5, seed=0)
    assert len(folds) == 5

    seen_in_test = []
    for train, val, test in folds:
        # the three sets must be disjoint -- a leaked subject inflates every
        # number downstream and is invisible in the results
        assert not (set(train) & set(val)), set(train) & set(val)
        assert not (set(train) & set(test)), set(train) & set(test)
        assert not (set(val) & set(test)), set(val) & set(test)
        assert set(train) | set(val) | set(test) == set(subs), "every subject must be used"
        assert len(val) >= 1 and len(train) >= 1 and len(test) >= 1
        seen_in_test.extend(test)
    # every subject tested exactly once -- that is what makes the spread across
    # folds a between-subject error bar rather than a resampling artifact
    assert sorted(seen_in_test) == sorted(subs), "each subject must be tested exactly once"

    # same seed -> same folds (a results table must be reproducible)
    assert subject_folds(subs, 5, seed=0) == folds
    assert subject_folds(subs, 5, seed=1) != folds
    # order of the input list must not matter
    assert subject_folds(list(reversed(subs)), 5, seed=0) == folds

    try:
        subject_folds(["a", "b"], k=5)
    except ValueError:
        pass
    else:
        raise AssertionError("5-fold with 2 subjects must raise, not silently degrade")

    agg = aggregate_folds([{"MAE": 3.0, "null_MAE": 8.0}, {"MAE": 5.0, "null_MAE": 8.0}])
    assert abs(agg["mean"] - 4.0) < 1e-9 and abs(agg["sd"] - np.sqrt(2)) < 1e-9
    assert agg["beats_null"] is True
    assert aggregate_folds([{"MAE": 9.0, "null_MAE": 8.0}])["beats_null"] is False

    print("eval_harness.py self-check passed")
    print(f"  (timing bug demo: wrong-fps GT estimate was {wrong_bpm:.1f} bpm vs true {ppg_true_bpm} bpm; "
          f"fixed estimate is {correct_bpm:.1f} bpm)")
    print(f"  (quantization floor at T=160, 30fps: FFT bin = {bin_width_bpm:.2f} bpm; on a PERFECT "
          f"sinusoid, unpadded MAE = {mae_unpadded:.2f} bpm -> zero-padded x8 MAE = {mae_padded:.2f} bpm)")


if __name__ == "__main__":
    _self_check()
