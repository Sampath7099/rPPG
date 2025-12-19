"""Temporal instrumentation: how far a model can see, and which moments it uses."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FPS = 30.0


def temporal_span(model, T: int = 160, in_ch: int = 3, size: int = 32,
                  device=None, eps: float = 1e-6) -> int:
    """Measured temporal receptive field, in frames."""
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()

    x = torch.zeros(1, in_ch, T, size, size, device=device)
    mid = T // 2
    with torch.no_grad():
        base = model(x)
        x_pert = x.clone()
        x_pert[:, :, mid] = 1.0
        pert = model(x_pert)

    if was_training:
        model.train()

    changed = (pert - base).abs()[0] > eps
    idx = changed.nonzero().flatten()
    if idx.numel() == 0:
        return 0
    return int(idx.max() - idx.min() + 1)


class TDCBlock(nn.Module):
    """conv_block with a learnable state-versus-change knob."""

    def __init__(self, cin: int, cout: int, dilation: int = 1, theta_init: float = 0.5):
        super().__init__()
        if not 0.0 < theta_init < 1.0:
            raise ValueError(f"theta_init must be strictly inside (0,1), got {theta_init}")
        self.conv = nn.Conv3d(cin, cout, kernel_size=(3, 3, 3),
                              padding=(dilation, 1, 1), dilation=(dilation, 1, 1))
        # logit so the optimiser is unconstrained; sigmoid keeps theta in [0,1]
        self.theta_logit = nn.Parameter(
            torch.tensor(float(np.log(theta_init / (1 - theta_init)))))
        self.norm = nn.BatchNorm3d(cout)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

    @property
    def theta(self) -> torch.Tensor:
        return torch.sigmoid(self.theta_logit)

    def forward(self, x):
        out = self.conv(x)
        if self.theta_logit.requires_grad or self.theta.item() != 0.0:
            w = self.conv.weight                     # (cout, cin, 3, kh, kw), dim 2 is time
            # the two off-centre temporal taps; index 1 is t itself, and this
            # stays correct under any dilation because dilation moves where the
            # taps sample, not where they sit in the weight tensor
            w_off = w[:, :, 0] + w[:, :, 2]          # (cout, cin, kh, kw)
            diff = F.conv3d(x, w_off.unsqueeze(2), padding=(0, 1, 1))
            out = out - self.theta * diff
        return self.pool(self.act(self.norm(out)))


class PhysNetTDC(nn.Module):
    """PhysNet with every conv_block replaced by a TDCBlock."""

    def __init__(self, in_ch: int = 3, dilations=(1, 1, 1, 1), theta_init: float = 0.5):
        super().__init__()
        if len(dilations) != 4:
            raise ValueError(f"expected 4 dilations, got {dilations}")
        widths = [(in_ch, 32), (32, 64), (64, 64), (64, 64)]
        self.blocks = nn.ModuleList([TDCBlock(a, b, d, theta_init)
                                     for (a, b), d in zip(widths, dilations)])
        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        self.head = nn.Conv3d(64, 1, kernel_size=1)

    def thetas(self):
        """The learned state-vs-change preference of each block, in [0,1]."""
        return [float(b.theta.item()) for b in self.blocks]

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(self.spatial_pool(x)).squeeze(-1).squeeze(-1).squeeze(1)


def analytic_span(kernel: int, dilations) -> int:
    """1 + sum((k-1) * d). Only valid with no temporal stride or pooling --
    true for conv_block, and temporal_span() is what checks it stays true.
    """
    return 1 + sum((kernel - 1) * d for d in dilations)


def span_as_cycles(span_frames: int, bpm: float = 72.0, fps: float = FPS) -> float:
    """What fraction of one cardiac cycle a span covers. The quantity that
    actually matters: below 1.0 the model cannot observe a full beat.
    """
    return span_frames / (60.0 / bpm * fps)


# ---------------------------------------------------------------------------
# which moments carry the pulse
# ---------------------------------------------------------------------------

def cardiac_phase(gt_ppg: np.ndarray, fps: float = FPS) -> np.ndarray:
    """(T,) ground-truth waveform -> (T,) phase in [0,1), 0 = systolic peak."""
    from scipy.signal import find_peaks

    sig = np.asarray(gt_ppg, dtype=float)
    sig = sig - sig.mean()
    # a beat cannot be shorter than 240bpm; that bound stops noise spikes being
    # counted as beats, which would scramble every phase assignment after them
    min_distance = max(1, int(fps * 60.0 / 240.0))
    peaks, _ = find_peaks(sig, distance=min_distance)

    phase = np.full(len(sig), np.nan)
    for a, b in zip(peaks[:-1], peaks[1:]):
        if b > a:
            phase[a:b] = np.linspace(0.0, 1.0, b - a, endpoint=False)
    return phase


def frame_attribution(model, window: np.ndarray, gt_wave: np.ndarray,
                      device=None) -> np.ndarray:
    """(T,) per-frame |d(loss)/d(input)| -- how much each frame matters."""
    from physnet import neg_pearson_loss

    device = device or next(model.parameters()).device
    model.eval()
    x = torch.as_tensor(window, dtype=torch.float32, device=device).unsqueeze(0)
    x.requires_grad_(True)
    y = torch.as_tensor(gt_wave, dtype=torch.float32, device=device).unsqueeze(0)

    loss = neg_pearson_loss(model(x), y)
    model.zero_grad(set_to_none=True)
    loss.backward()
    # sum |grad| over channels and space -> one number per frame
    return x.grad.abs()[0].sum(dim=(0, 2, 3)).detach().cpu().numpy()


def attribution_by_phase(attribution: np.ndarray, phase: np.ndarray,
                         n_bins: int = 10) -> np.ndarray:
    """Average attribution per cardiac-phase bin. NaN phases are dropped."""
    attribution, phase = np.asarray(attribution, float), np.asarray(phase, float)
    ok = np.isfinite(phase) & np.isfinite(attribution)
    if not ok.any():
        return np.full(n_bins, np.nan)
    a, p = attribution[ok], phase[ok]
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    out = np.array([a[idx == b].mean() if (idx == b).any() else np.nan
                    for b in range(n_bins)])
    m = np.nanmean(out)
    return out / m if m > 0 else out


def concentration(profile: np.ndarray) -> float:
    """Peak-bin over mean. 1.0 = perfectly flat (every moment equally useful)."""
    profile = np.asarray(profile, float)
    if not np.isfinite(profile).any():
        return float("nan")
    return float(np.nanmax(profile) / np.nanmean(profile))


def _self_check():
    from physnet import PhysNet

    torch.manual_seed(0)

    # --- span: measured must match analytic, for every dilation config ------
    print("  measured temporal span vs analytic:")
    for d in [(1, 1, 1, 1), (1, 2, 3, 4), (1, 2, 4, 8)]:
        model = PhysNet(dilations=d)
        measured, expected = temporal_span(model, T=200), analytic_span(3, d)
        assert measured == expected, (d, measured, expected)
        print(f"    dilations {str(d):<12} span {measured:>3} frames "
              f"= {span_as_cycles(measured):.2f} cycles @72bpm")

    # the fact this study addresses
    assert span_as_cycles(temporal_span(PhysNet())) < 0.5, \
        "PhysNet should see well under half a cardiac cycle"
    # and dilation must fix it without touching parameters (asserted in physnet)
    assert span_as_cycles(temporal_span(PhysNet(dilations=(1, 2, 4, 8)))) > 1.0

    # span must not depend on input channel count (the lag-bank arm uses 12)
    assert temporal_span(PhysNet(in_ch=12), in_ch=12) == temporal_span(PhysNet())

    # --- PhysNetTDC: same model, plus four readable scalars -----------------
    from physnet import PhysNet as _PhysNet
    tdc = PhysNetTDC()
    assert tdc(torch.randn(2, 3, 64, 32, 32)).shape == (2, 64)
    assert len(tdc.thetas()) == 4 and all(0 <= t <= 1 for t in tdc.thetas())
    # costs exactly four scalars over the plain model -- so a difference in
    # results cannot be attributed to added capacity
    extra = (sum(p.numel() for p in tdc.parameters())
             - sum(p.numel() for p in _PhysNet().parameters()))
    assert extra == 4, f"PhysNetTDC should add exactly 4 parameters, added {extra}"
    # span must match the plain model at the same dilations: TDC widens what the
    # block looks AT, not how far it reaches
    for d in [(1, 1, 1, 1), (1, 2, 3, 4)]:
        assert temporal_span(PhysNetTDC(dilations=d), T=200) == \
               temporal_span(_PhysNet(dilations=d), T=200), d

    # --- cardiac phase ------------------------------------------------------
    fps, T = FPS, 300
    t = np.arange(T) / fps
    bpm = 72.0
    wave = np.sin(2 * np.pi * (bpm / 60.0) * t - np.pi / 2)   # peaks at known spots
    ph = cardiac_phase(wave, fps)
    valid = np.isfinite(ph)
    assert valid.sum() > 0.7 * T, f"only {valid.sum()}/{T} frames got a phase"
    assert 0.0 <= np.nanmin(ph) and np.nanmax(ph) < 1.0
    # phase must advance monotonically inside a beat and wrap at the peak
    d = np.diff(ph[valid])
    assert (d[d > 0].size) > (d[d < 0].size) * 5, "phase should mostly increase"

    # --- attribution: a known answer ---------------------------------------
    # A model is not needed to test the binning: inject attribution that is
    # large only at phase ~0.25 and confirm the profile finds it there.
    fake_attr = np.where((ph >= 0.2) & (ph < 0.3), 10.0, 1.0)
    prof = attribution_by_phase(fake_attr, ph, n_bins=10)
    assert int(np.nanargmax(prof)) == 2, (prof, "peak should land in bin 2 (phase 0.2-0.3)")
    assert concentration(prof) > 2.0, concentration(prof)

    # a flat attribution must report concentration ~1.0 -- this is the negative
    # control for the attribution gate, so that "no concentration" is detectable
    flat = attribution_by_phase(np.ones(T), ph, n_bins=10)
    assert abs(concentration(flat) - 1.0) < 0.05, concentration(flat)

    # --- attribution end to end on a real model ----------------------------
    model = PhysNet()
    win = np.random.default_rng(0).standard_normal((3, 64, 32, 32)).astype(np.float32)
    attr = frame_attribution(model, win, np.sin(np.linspace(0, 6.28 * 3, 64)))
    assert attr.shape == (64,) and np.isfinite(attr).all() and attr.sum() > 0

    # an untrained model should not show strong phase structure -- if it did,
    # the metric would be reading architecture rather than learned behaviour
    assert concentration(attribution_by_phase(attr, cardiac_phase(
        np.sin(np.linspace(0, 6.28 * 3, 64)), fps), n_bins=5)) < 3.0

    # --- TDCBlock: theta must be real, and must be identifiable ------------
    torch.manual_seed(0)
    blk = TDCBlock(3, 8)
    xb = torch.randn(2, 3, 32, 16, 16)
    assert blk(xb).shape == (2, 8, 32, 8, 8)
    assert abs(blk.theta.item() - 0.5) < 1e-6, blk.theta.item()

    # theta=0 must reproduce a plain convolution exactly -- if it does not, the
    # difference term is leaking in and every reported theta is off by that leak
    b0 = TDCBlock(3, 8, theta_init=0.5)
    with torch.no_grad():
        b0.theta_logit.fill_(-30.0)          # sigmoid -> ~0
    b0.eval()
    plain = nn.Sequential(b0.conv, b0.norm, b0.act, b0.pool).eval()
    with torch.no_grad():
        assert torch.allclose(b0(xb), plain(xb), atol=1e-5), "theta=0 must be a vanilla conv"

    # theta must actually change the output (not a no-op absorbed downstream)
    b1 = TDCBlock(3, 8); b1.eval()
    with torch.no_grad():
        lo = b1(xb).clone()
        b1.theta_logit.fill_(3.0)
        hi = b1(xb)
    assert (hi - lo).abs().max() > 1e-3, "theta had no effect on the output"

    # gradient must reach theta
    b2 = TDCBlock(3, 8)
    b2(xb).sum().backward()
    assert b2.theta_logit.grad is not None and b2.theta_logit.grad.abs().item() > 0

    # Identifiability test: in the change-task the label is in frame differences
    # (theta should rise); in the state-task it is the constant offset (theta should fall).
    def _train_theta(task, steps=120, seed=0):
        torch.manual_seed(seed)
        block = TDCBlock(1, 4)
        head = nn.Linear(4, 1)
        opt = torch.optim.Adam(list(block.parameters()) + list(head.parameters()), lr=0.05)
        g = torch.Generator().manual_seed(seed + 1)
        for _ in range(steps):
            offset = torch.randn(8, 1, 1, 1, 1, generator=g) * 5.0
            ramp = torch.randn(8, 1, 1, 1, 1, generator=g)
            t = torch.linspace(0, 1, 16).view(1, 1, 16, 1, 1)
            x = offset + ramp * t + 0.05 * torch.randn(8, 1, 16, 8, 8, generator=g)
            y = (ramp if task == "change" else offset).view(8, 1)
            feat = block(x).mean(dim=(2, 3, 4))
            loss = ((head(feat) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        return block.theta.item()

    theta_change = _train_theta("change")
    theta_state = _train_theta("state")
    assert theta_change > theta_state + 0.02, (
        f"theta must move APART on tasks with opposite answers, else it is not "
        f"identifiable and no reported value means anything: "
        f"change-task {theta_change:.3f} vs state-task {theta_state:.3f}")

    print("temporal.py self-check passed")
    print(f"  (learnable theta is identifiable: trained to {theta_change:.3f} on a task "
          f"whose answer is in the CHANGE, {theta_state:.3f} when it is in the STATE)")
    print(f"  (PhysNet as shipped sees {temporal_span(PhysNet())} frames = "
          f"{span_as_cycles(temporal_span(PhysNet())):.0%} of a 72bpm cycle; "
          f"dilations (1,2,4,8) reach "
          f"{span_as_cycles(temporal_span(PhysNet(dilations=(1,2,4,8)))):.0%} "
          f"for ZERO extra parameters)")


if __name__ == "__main__":
    _self_check()
