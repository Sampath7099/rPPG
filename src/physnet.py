"""PhysNet: the deep-learning baseline. A small 3D-CNN mapping a face-ROI clip
directly to a pulse waveform, trained with a negative-Pearson-correlation loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sep_conv_block(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    """Factorised alternative to conv_block: a temporal-only (3,1,1) conv followed
    by a depthwise spatial (1,3,3) conv, instead of one joint (3,3,3).
    """
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel_size=(3, 1, 1),
                  padding=(dilation, 0, 0), dilation=(dilation, 1, 1)),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
        nn.Conv3d(cout, cout, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=cout),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
    )


def conv_block(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    """Shared building block: spatial-only downsampling 3D conv (no temporal
    down/up-sampling -- see module docstring).
    """
    return nn.Sequential(
        nn.Conv3d(cin, cout, kernel_size=(3, 3, 3),
                  padding=(dilation, 1, 1), dilation=(dilation, 1, 1)),
        nn.BatchNorm3d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
    )


class PhysNet(nn.Module):
    def __init__(self, in_ch: int = 3, dilations=(1, 1, 1, 1), separable: bool = False):
        """in_ch defaults to 3 (RGB). Set it to 3*len(lags) to feed
        frontend.lag_difference_bank output instead -- the input-side route to
        temporal context.
        """
        super().__init__()
        if len(dilations) != 4:
            raise ValueError(f"expected 4 dilations, one per conv_block, got {dilations}")
        self.dilations = tuple(dilations)
        block = sep_conv_block if separable else conv_block
        self.encoder = nn.Sequential(
            block(in_ch, 32, dilations[0]),   # 32x32 -> 16x16
            block(32, 64, dilations[1]),      # 16x16 -> 8x8
            block(64, 64, dilations[2]),      # 8x8 -> 4x4
            block(64, 64, dilations[3]),      # 4x4 -> 2x2
        )
        self.spatial_pool = nn.AdaptiveAvgPool3d((None, 1, 1))
        self.head = nn.Conv3d(64, 1, kernel_size=1)

    def forward(self, x):
        """x: (B, in_ch, T, 32, 32) -> (B, T) predicted pulse waveform."""
        feat = self.encoder(x)
        feat = self.spatial_pool(feat)
        out = self.head(feat)
        return out.squeeze(-1).squeeze(-1).squeeze(1)


def neg_pearson_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Negative Pearson correlation, averaged over the batch. Standard rPPG
    loss (since absolute waveform amplitude is meaningless, only shape/timing
    matters) -- used since the original PhysNet paper.
    """
    pred = pred - pred.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)
    num = (pred * target).sum(dim=1)
    denom = torch.sqrt((pred**2).sum(dim=1) * (target**2).sum(dim=1) + 1e-8)
    return (1 - num / denom).mean()


def spectral_loss(pred: torch.Tensor, hr_bpm: torch.Tensor, fps: float = 30.0,
                  band=(0.7, 4.0), pad: int = 8) -> torch.Tensor:
    """Cross-entropy between the predicted in-band power spectrum and the bin
    holding the ground-truth heart rate.
    """
    if pred.ndim != 2:
        raise ValueError(f"expected (B, T) predictions, got {tuple(pred.shape)}")
    n = pred.shape[1] * pad
    spec = torch.fft.rfft(pred - pred.mean(dim=1, keepdim=True), n=n, dim=1).abs() ** 2
    freqs = torch.fft.rfftfreq(n, d=1.0 / fps).to(pred.device)
    sel = (freqs >= band[0]) & (freqs <= band[1])
    target = (freqs[sel][None, :] - (hr_bpm.to(pred.device) / 60.0)[:, None]).abs().argmin(dim=1)
    return F.cross_entropy(torch.log(spec[:, sel] + 1e-8), target)


def _self_check():
    torch.manual_seed(0)
    model = PhysNet()
    x = torch.randn(2, 3, 160, 32, 32)
    out = model(x)
    assert out.shape == (2, 160), out.shape

    # in_ch is the lag-bank hook: 4 lags x 3 channels = 12 input channels
    model12 = PhysNet(in_ch=12)
    assert model12(torch.randn(2, 12, 160, 32, 32)).shape == (2, 160)

    # dilation must BE free. The whole span-vs-route comparison rests on the
    # architecture arm and the input arm having identical capacity -- if
    # dilation added parameters, a win could just be the extra capacity.
    base = sum(p.numel() for p in PhysNet().parameters())
    for d in [(1, 2, 3, 4), (1, 2, 4, 8), (1, 3, 9, 27)]:
        m = PhysNet(dilations=d)
        assert sum(p.numel() for p in m.parameters()) == base, (d, "dilation changed param count")
        assert m(torch.randn(1, 3, 160, 32, 32)).shape == (1, 160), d

    # the temporal axis must survive every dilation: T frames in, T out
    for d in [(1, 1, 1, 1), (1, 2, 4, 8)]:
        for T in (64, 160):
            assert PhysNet(dilations=d)(torch.randn(1, 3, T, 32, 32)).shape == (1, T), (d, T)

    try:
        PhysNet(dilations=(1, 2, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong-length dilations must raise, not silently misconfigure")

    identical = torch.randn(4, 50)
    assert neg_pearson_loss(identical, identical).item() < 1e-4

    anti = -identical
    loss_anti = neg_pearson_loss(identical, anti).item()
    assert abs(loss_anti - 2.0) < 1e-3, loss_anti

    # --- spectral_loss ------------------------------------------------------
    fps, T = 30.0, 160
    t = torch.arange(T, dtype=torch.float32) / fps
    bpms = torch.tensor([48.0, 72.0, 120.0, 180.0])
    sines = torch.sin(2 * torch.pi * (bpms[:, None] / 60.0) * t[None, :])

    # the same waveform scored against the right hr must beat every wrong hr --
    # this is the whole point of the term, and it fails if the bin lookup or the
    # band mask is off by one
    right = spectral_loss(sines, bpms, fps).item()
    wrong = spectral_loss(sines, bpms.flip(0), fps).item()
    assert right < wrong - 1.0, (right, wrong)

    # neg_pearson is blind to the failure this term catches: a 5-bpm-off
    # sinusoid still correlates well, but must cost more spectrally
    off = torch.sin(2 * torch.pi * ((bpms[:, None] + 5.0) / 60.0) * t[None, :])
    assert spectral_loss(off, bpms, fps).item() > right, "5 bpm error must be penalised"

    # out-of-band energy must not be mistaken for a peak: 0.2 Hz (12 bpm) is
    # below the band, so it must score no better than the correct in-band tone
    dc_drift = torch.sin(2 * torch.pi * 0.2 * t)[None, :].repeat(4, 1)
    assert spectral_loss(dc_drift, bpms, fps).item() > right

    # it has to be trainable, not merely computable
    p = sines.clone().requires_grad_(True)
    spectral_loss(p, bpms, fps).backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()

    try:
        spectral_loss(torch.randn(2, 3, 160), bpms, fps)
    except ValueError:
        pass
    else:
        raise AssertionError("non-(B,T) input must raise, not silently misbroadcast")

    # --- sep_conv_block -----------------------------------------------------
    sep = PhysNet(separable=True)
    assert sep(torch.randn(2, 3, 160, 32, 32)).shape == (2, 160)
    sep_p = sum(p.numel() for p in sep.parameters())
    assert sep_p < base / 5, f"separable must be >5x smaller, got {base} -> {sep_p}"

    # separability must not break the dilation contract the study rests on
    for d in [(1, 2, 3, 4), (1, 2, 4, 8)]:
        m = PhysNet(dilations=d, separable=True)
        assert sum(p.numel() for p in m.parameters()) == sep_p, (d, "dilation changed params")
        assert m(torch.randn(1, 3, 160, 32, 32)).shape == (1, 160), d
    assert PhysNet(in_ch=9, separable=True)(torch.randn(1, 9, 160, 32, 32)).shape == (1, 160)

    print("physnet.py self-check passed")
    print(f"  (dense {base:,} params -> separable {sep_p:,}, {base / sep_p:.1f}x smaller)")


if __name__ == "__main__":
    _self_check()
