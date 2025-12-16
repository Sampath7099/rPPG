"""Classical (training-free) rPPG baselines: GREEN, CHROM, POS."""
from __future__ import annotations

import numpy as np

from eval_harness import bandpass


def rgb_signal_from_roi(roi: np.ndarray) -> np.ndarray:
    """roi: (T, H, W, 3) uint8 crop sequence -> (T, 3) mean RGB per frame."""
    return roi.reshape(roi.shape[0], -1, 3).mean(axis=1)


def green_method(rgb: np.ndarray, fps: float) -> np.ndarray:
    return bandpass(rgb[:, 1], fps)


def chrom_method(rgb: np.ndarray, fps: float) -> np.ndarray:
    """de Haan & Jeanne's chrominance method."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    rn, gn, bn = r / r.mean(), g / g.mean(), b / b.mean()
    xf = bandpass(3 * rn - 2 * gn, fps)
    yf = bandpass(1.5 * rn + gn - 1.5 * bn, fps)
    alpha = xf.std() / (yf.std() + 1e-8)
    return xf - alpha * yf


def pos_method(rgb: np.ndarray, fps: float) -> np.ndarray:
    """Wang et al.'s plane-orthogonal-to-skin method. Same correction as CHROM:
    the projection weight is computed on the filtered signals, since the ratio
    of standard deviations is meant to describe the pulse band, not the drift.
    """
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    rn, gn, bn = r / r.mean(), g / g.mean(), b / b.mean()
    s1 = bandpass(gn - bn, fps)
    s2 = bandpass(-2 * rn + gn + bn, fps)
    alpha = s1.std() / (s2.std() + 1e-8)
    return s1 + alpha * s2


def _self_check():
    from eval_harness import hr_from_signal

    fps = 30.0
    t = np.arange(0, 10, 1 / fps)
    true_bpm = 75.0
    pulse = np.sin(2 * np.pi * (true_bpm / 60.0) * t)

    rng = np.random.default_rng(0)
    # a pulsatile component riding on top of a much larger DC skin-tone offset,
    # roughly matching real rPPG signal statistics (tiny AC on a large DC)
    r = 180 + 2 * pulse + 0.5 * rng.standard_normal(len(t))
    g = 140 + 3 * pulse + 0.5 * rng.standard_normal(len(t))
    b = 120 + 1 * pulse + 0.5 * rng.standard_normal(len(t))
    rgb = np.stack([r, g, b], axis=1)

    for name, fn in [("GREEN", green_method), ("CHROM", chrom_method), ("POS", pos_method)]:
        est_bpm = hr_from_signal(fn(rgb, fps), fps)
        assert abs(est_bpm - true_bpm) < 5.0, (name, est_bpm, true_bpm)

    print("baselines.py self-check passed")


if __name__ == "__main__":
    _self_check()
