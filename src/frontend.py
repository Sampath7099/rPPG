"""Input representation shared by every model: temporal normalisation (Wang et al.,
arXiv 2411.15283) and a lag-difference bank."""
from __future__ import annotations

import numpy as np

DEFAULT_LAGS = (2, 5, 9, 14)


def temporal_normalize(x: np.ndarray, axis: int = -4, eps: float = 1e-6) -> np.ndarray:
    """Per-pixel linear detrend over time, then per-pixel RMS normalization."""
    x = np.moveaxis(np.asarray(x, dtype=np.float32), axis, 0)  # time first
    T = x.shape[0]
    if T < 2:
        raise ValueError(f"need at least 2 frames to detrend, got {T}")

    t = np.arange(T, dtype=np.float32)
    t -= t.mean()                                  # centered -> intercept is just mean(x)
    t_shaped = t.reshape(-1, *([1] * (x.ndim - 1)))

    slope = (t_shaped * x).sum(axis=0) / (t**2).sum()
    detrended = x - slope * t_shaped - x.mean(axis=0)
    rms = np.sqrt((detrended**2).mean(axis=0) + eps)
    return np.moveaxis(detrended / rms, 0, axis)


def lag_difference_bank(x: np.ndarray, lags=DEFAULT_LAGS, axis: int = -4) -> np.ndarray:
    """Stack lag-k frame differences along the channel (last) axis."""
    x = np.moveaxis(np.asarray(x, dtype=np.float32), axis, 0)  # (T, ...)
    out = []
    for k in lags:
        if not 1 <= k < x.shape[0]:
            raise ValueError(f"lag {k} out of range for T={x.shape[0]}")
        # edge-pad with frame 0 (np.roll would wrap and create a fake jump at the boundary)
        shifted = np.concatenate([np.repeat(x[:1], k, axis=0), x[:-k]], axis=0)
        out.append(x - shifted)
    return np.moveaxis(np.concatenate(out, axis=-1), 0, axis)


def _measure_gain(lag, bpm, fps=30.0, T=600, seed=0, skip=None):
    """Empirical pulse-to-noise gain of ONE lag at one heart rate: output
    amplitude for a unit sinusoid over output amplitude for unit white noise.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fps
    sig = np.sin(2 * np.pi * (bpm / 60.0) * t).reshape(T, 1, 1, 1)
    noise = rng.standard_normal((T, 1, 1, 1))

    # every variant must drop the same number of leading frames, or the
    # identity baseline gets compared on a different span than the lags
    if skip is None:
        skip = max(DEFAULT_LAGS)

    def transform(a):
        return a if lag is None else lag_difference_bank(a, (lag,), axis=0)

    def rms(a):
        out = transform(a)[skip:]
        return float(np.sqrt((out**2).mean(axis=(0, 1, 2))).max())

    return rms(sig) / rms(noise)


def _self_check():
    rng = np.random.default_rng(0)
    T, H, W, C = 64, 8, 8, 3

    # --- temporal_normalize -------------------------------------------------
    base = np.sin(np.linspace(0, 6.28 * 4, T)).reshape(T, 1, 1, 1)
    x = np.broadcast_to(base, (T, H, W, C)).copy()

    # each pixel gets its OWN brightness offset, scale, and linear drift -- all
    # three are nuisances TN is supposed to erase
    offset = rng.uniform(40, 200, (1, H, W, C))
    scale = rng.uniform(0.5, 3.0, (1, H, W, C))
    drift = rng.uniform(-0.5, 0.5, (1, H, W, C)) * np.arange(T).reshape(T, 1, 1, 1)
    noisy = x * scale + offset + drift

    out = temporal_normalize(noisy, axis=0)
    # float32 tolerances: inputs are O(200), output is RMS-normalised
    assert np.abs(out.mean(axis=0)).max() < 1e-3, out.mean(axis=0).max()
    assert np.abs(np.sqrt((out**2).mean(axis=0)) - 1.0).max() < 1e-3

    # every pixel carried the same waveform under different offset/scale/drift,
    # so after normalization every pixel must collapse onto the same trace
    spread = out.reshape(T, -1).std(axis=1).max()
    assert spread < 1e-3, f"pixels should collapse to one shared trace, spread={spread}"

    # a pure linear ramp is 100% trend and must normalize to ~nothing
    ramp = np.arange(T, dtype=np.float32).reshape(T, 1, 1, 1) * np.ones((1, H, W, C))
    ramp_out = temporal_normalize(ramp, axis=0)
    assert np.abs(ramp_out).max() < 1e-2, np.abs(ramp_out).max()

    # the (N_ROI, T, H, W, C) layout must work with the default axis
    rois = rng.integers(0, 255, (3, T, H, W, C)).astype(np.uint8)
    assert temporal_normalize(rois).shape == rois.shape

    # --- lag_difference_bank ------------------------------------------------
    banked = lag_difference_bank(rois)
    assert banked.shape == (3, T, H, W, C * len(DEFAULT_LAGS)), banked.shape
    # exact contract per lag: true lag-k difference after the ramp-in, and
    # x[t]-x[0] before it -- not a wrap-around from the end of the window
    ref = rois.astype(np.float32)
    for i, k in enumerate(DEFAULT_LAGS):
        block = banked[..., i * C:(i + 1) * C]
        assert np.array_equal(block[:, k:], ref[:, k:] - ref[:, :-k]), f"lag {k} body wrong"
        assert np.array_equal(block[:, :k], ref[:, :k] - ref[:, :1]), f"lag {k} ramp-in wrong"
        assert np.abs(block[:, 0]).max() == 0.0, f"lag {k} frame 0 should be exactly zero"

    # a constant video has no change at any lag
    assert np.abs(lag_difference_bank(np.full((3, T, H, W, C), 77.0))).max() == 0.0

    # --- the claim that justifies the bank existing -------------------------
    # NOTE the identity row. Omitting it (as an earlier version did) compares
    # the bank only against lag-1 and overstates the case.
    band_bpm = list(range(42, 241, 2))
    worst_ident = min(_measure_gain(None, b) for b in band_bpm)
    worst_lag1 = min(_measure_gain(1, b) for b in band_bpm)
    worst_lag12 = min(_measure_gain(12, b) for b in band_bpm)
    worst_best = min(max(_measure_gain(k, b) for k in DEFAULT_LAGS) for b in band_bpm)
    worst_mean = min(sum(_measure_gain(k, b) for k in DEFAULT_LAGS) / len(DEFAULT_LAGS)
                     for b in band_bpm)

    # lag-1 alone is the worst choice anywhere in the band
    assert worst_lag1 < 0.10, worst_lag1
    # lag-12's null at 150 bpm is total, which is why one long lag is unsafe
    assert worst_lag12 < 0.01, worst_lag12
    assert _measure_gain(12, 150) < 0.01, "expected lag-12 to null 150 bpm exactly"
    # the bank beats lag-1 by an order of magnitude on both aggregates
    assert worst_best > 10 * worst_lag1, (worst_best, worst_lag1)
    assert worst_mean > 5 * worst_lag1, (worst_mean, worst_lag1)
    # ...but it does not dominate doing nothing. Asserted so the honest
    # ordering is enforced rather than remembered: identity sits between the
    # bank's two aggregates, so this metric alone cannot justify differencing.
    assert worst_mean < worst_ident < worst_best, (worst_mean, worst_ident, worst_best)

    print("frontend.py self-check passed")
    print(f"  (worst-case pulse-to-noise gain over 42-240 bpm: identity (no differencing) "
          f"= {worst_ident:.3f}, bank {DEFAULT_LAGS} = {worst_best:.3f} best-channel / "
          f"{worst_mean:.3f} mean-channel, lag-1 = {worst_lag1:.3f}, "
          f"lag-12 = {worst_lag12:.3f} (null at 150 bpm))")
    print(f"  (bank beats lag-1 by {worst_best / worst_lag1:.1f}x, but identity sits "
          f"BETWEEN the bank's aggregates -- this metric does not justify differencing "
          f"on its own; see the docstring)")


if __name__ == "__main__":
    _self_check()
