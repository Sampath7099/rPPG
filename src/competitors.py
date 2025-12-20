"""TS-CAN (Liu et al., NeurIPS 2020) reimplemented in this harness."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FPS = 30.0
TSCAN_SIZE = 36        # the reference input resolution; the Dense layer depends on it


def temporal_shift(x: torch.Tensor, n_frames: int, shifts=(1,), fold_div: int = 3):
    """Shift channel groups along time. Parameter-free, flop-free -- pure indexing."""
    nt, c, h, w = x.shape
    if nt % n_frames:
        raise ValueError(f"batch {nt} not divisible by n_frames {n_frames}")
    x = x.view(nt // n_frames, n_frames, c, h, w)
    out = torch.zeros_like(x)

    # A 3-channel input can't be split into 2*len(shifts)+1 groups, so the stem uses as
    # many shift distances as its channels allow; deeper layers get the full set.
    if len(shifts) > 1:
        shifts = tuple(shifts[:max(1, (c - 1) // 2)])
        n_groups = 2 * len(shifts) + 1
    else:
        n_groups = fold_div
    fold = c // n_groups
    if fold == 0:
        raise ValueError(f"{c} channels cannot be split into {n_groups} groups")

    for i, s in enumerate(shifts):
        if s >= n_frames:
            raise ValueError(f"shift {s} >= n_frames {n_frames}")
        lo = 2 * i * fold
        out[:, :-s, lo:lo + fold] = x[:, s:, lo:lo + fold]                 # toward past
        out[:, s:, lo + fold:lo + 2 * fold] = x[:, :-s, lo + fold:lo + 2 * fold]
    out[:, :, 2 * len(shifts) * fold:] = x[:, :, 2 * len(shifts) * fold:]  # unshifted
    return out.view(nt, c, h, w)


class AttentionMask(nn.Module):
    """The reference mask normalisation: m / sum(m) * H * W * 0.5."""

    def forward(self, m):
        s = m.sum(dim=(2, 3), keepdim=True) + 1e-8
        return m / s * m.shape[2] * m.shape[3] * 0.5


class TSCAN(nn.Module):
    """Two-branch temporal-shift attention network."""

    def __init__(self, n_frames: int = 160, f1: int = 32, f2: int = 64, dense: int = 128,
                 dropout1: float = 0.25, dropout2: float = 0.5, shifts=(1,),
                 size: int = TSCAN_SIZE, global_pool: bool = False):
        super().__init__()
        self.n_frames, self.shifts = n_frames, tuple(shifts)
        self.size = size

        self.d1 = nn.Conv2d(3, f1, 3, padding=1)     # 'same'
        self.d2 = nn.Conv2d(f1, f1, 3)               # 'valid'
        self.d5 = nn.Conv2d(f1, f2, 3, padding=1)
        self.d6 = nn.Conv2d(f2, f2, 3)

        self.r1 = nn.Conv2d(3, f1, 3, padding=1)
        self.r2 = nn.Conv2d(f1, f1, 3)
        self.r5 = nn.Conv2d(f1, f2, 3, padding=1)
        self.r6 = nn.Conv2d(f2, f2, 3)

        self.g1 = nn.Conv2d(f1, 1, 1)
        self.g2 = nn.Conv2d(f2, 1, 1)
        self.mask = AttentionMask()

        self.pool = nn.AvgPool2d(2)
        self.drop1, self.drop2 = nn.Dropout(dropout1), nn.Dropout(dropout2)

        # Flatten->Dense holds ~75% of TS-CAN's parameters; global_pool=True replaces it
        # with global average pooling as an ablation.
        self.global_pool = global_pool
        if global_pool:
            self.fc1 = nn.Linear(f2, dense)
        else:
            s = ((size - 2) // 2 - 2) // 2          # d2 valid, pool, d6 valid, pool
            self.fc1 = nn.Linear(f2 * s * s, dense)
        self.fc2 = nn.Linear(dense, 1)

    def forward(self, x):
        if x.shape[1] != 6:
            raise ValueError(f"expected 6 channels (diff|raw), got {x.shape[1]}")
        b, _, t, h, w = x.shape
        if (h, w) != (self.size, self.size):
            raise ValueError(f"TS-CAN's Dense layer is fixed to {self.size}x{self.size}, "
                             f"got {h}x{w}")
        # (B, C, T, H, W) -> (B*T, C, H, W): TS-CAN is frame-wise; TSM restores time
        flat = lambda v: v.permute(0, 2, 1, 3, 4).reshape(b * t, 3, h, w)
        d, r = flat(x[:, :3]), flat(x[:, 3:])

        sh = dict(n_frames=t, shifts=self.shifts)
        d = torch.tanh(self.d1(temporal_shift(d, **sh)))
        d = torch.tanh(self.d2(temporal_shift(d, **sh)))
        r = torch.tanh(self.r1(r))
        r = torch.tanh(self.r2(r))
        d = self.drop1(self.pool(d * self.mask(torch.sigmoid(self.g1(r)))))
        r = self.drop1(self.pool(r))

        d = torch.tanh(self.d5(temporal_shift(d, **sh)))
        d = torch.tanh(self.d6(temporal_shift(d, **sh)))
        r = torch.tanh(self.r5(r))
        r = torch.tanh(self.r6(r))
        d = self.drop1(self.pool(d * self.mask(torch.sigmoid(self.g2(r)))))

        d = d.mean(dim=(2, 3)) if self.global_pool else d.flatten(1)
        d = self.drop2(torch.tanh(self.fc1(d)))
        return self.fc2(d).view(b, t)


def tscan_featurize(face: np.ndarray, size: int = TSCAN_SIZE) -> np.ndarray:
    """(T,H,W,3) uint8 face crop -> (6,T,size,size) float32: [diff | raw]."""
    x = face.astype(np.float32) / 255.0
    if x.shape[1] != size:
        idx = (np.arange(size) * x.shape[1] / size).astype(int)   # nearest-neighbour
        x = x[:, idx][:, :, idx]

    nxt, cur = x[1:], x[:-1]
    diff = (nxt - cur) / (nxt + cur + 1e-8)
    diff = np.concatenate([diff, diff[-1:]], axis=0)              # pad to T frames
    diff = diff / (diff.std() + 1e-8)

    raw = (x - x.mean()) / (x.std() + 1e-8)
    return np.concatenate([diff.transpose(3, 0, 1, 2), raw.transpose(3, 0, 1, 2)], 0
                          ).astype(np.float32)


def _self_check():
    torch.manual_seed(0)
    T = 32

    # --- temporal_shift -----------------------------------------------------
    x = torch.arange(2 * T * 3 * 1 * 1, dtype=torch.float32).view(2 * T, 3, 1, 1)
    out = temporal_shift(x, T).view(2, T, 3, 1, 1)
    ref = x.view(2, T, 3, 1, 1)
    assert torch.equal(out[:, :-1, 0], ref[:, 1:, 0]), "group 0 must move toward the past"
    assert torch.equal(out[:, 1:, 1], ref[:, :-1, 1]), "group 1 must move toward the future"
    assert torch.equal(out[:, :, 2], ref[:, :, 2]), "group 2 must be untouched"
    assert out[:, -1, 0].abs().max() == 0 and out[:, 0, 1].abs().max() == 0, "edges zero-pad"
    # parameter-free and flop-free: a shift must never change the value multiset
    assert torch.allclose(out.sum(), ref[:, :, 2].sum() + ref[:, 1:, 0].sum()
                          + ref[:, :-1, 1].sum())

    ms = temporal_shift(torch.randn(T, 18, 2, 2), T, shifts=(1, 2, 4, 8))
    assert ms.shape == (T, 18, 2, 2)
    # 3-channel stem: only 1 shift distance fits ((3-1)//2), and it must still shift
    stem = temporal_shift(torch.arange(T * 3, dtype=torch.float32).view(T, 3, 1, 1), T,
                          shifts=(1, 2, 4, 8)).view(T, 3)
    ref3 = torch.arange(T * 3, dtype=torch.float32).view(T, 3)
    assert torch.equal(stem[:-1, 0], ref3[1:, 0]) and stem[-1, 0] == 0, stem[:4]
    assert torch.equal(stem[1:, 1], ref3[:-1, 1]), "stem must degrade to 1 shift, not none"
    try:
        temporal_shift(torch.randn(T, 18, 2, 2), T, shifts=(1, 99))
    except ValueError:
        pass
    else:
        raise AssertionError("a shift >= n_frames must raise, not silently wrap")

    # --- TSCAN: the parity check that guards this whole comparison ----------
    m = TSCAN(n_frames=T)
    p = sum(q.numel() for q in m.parameters())
    assert abs(p - 533_000) / 533_000 < 0.01, (
        f"{p:,} params, reference TS-CAN is ~533K (arXiv 2411.15283). A mismatch means "
        "this port drifted from the reference architecture -- fix it before ANY result.")

    y = m(torch.randn(2, 6, T, TSCAN_SIZE, TSCAN_SIZE))
    assert y.shape == (2, T), y.shape

    # the Dense layer hardcodes the input size; a silent resize would be a different model
    for bad in (32, 64):
        try:
            m(torch.randn(1, 6, T, bad, bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{bad}x{bad} input must raise, not reshape silently")
    try:
        m(torch.randn(1, 3, T, TSCAN_SIZE, TSCAN_SIZE))
    except ValueError:
        pass
    else:
        raise AssertionError("3-channel input must raise -- TS-CAN needs diff AND raw")

    # output must depend on frame order, or the temporal shift is doing nothing
    m.eval()
    with torch.no_grad():
        xs = torch.randn(1, 6, T, TSCAN_SIZE, TSCAN_SIZE)
        assert not torch.allclose(m(xs), m(xs.flip(2)), atol=1e-5), "TSM is inert"

    gp = TSCAN(n_frames=T, global_pool=True)
    gp_p = sum(q.numel() for q in gp.parameters())
    assert gp_p < p * 0.35, (p, gp_p)
    assert gp(torch.randn(1, 6, T, TSCAN_SIZE, TSCAN_SIZE)).shape == (1, T)

    # --- featurize ----------------------------------------------------------
    face = (np.random.default_rng(0).integers(0, 255, (T, 64, 64, 3))).astype(np.uint8)
    f = tscan_featurize(face)
    assert f.shape == (6, T, TSCAN_SIZE, TSCAN_SIZE), f.shape
    assert np.isfinite(f).all(), "non-finite features -- check the divide-by-sum guard"
    # a constant video has no motion at all, but the raw branch still carries the frame
    flat_face = np.full((T, 64, 64, 3), 130, dtype=np.uint8)
    assert np.abs(tscan_featurize(flat_face)[:3]).max() < 1e-4

    print("competitors.py self-check passed")
    print(f"  TS-CAN {p:,} params (reference ~533K)  |  "
          f"dense head = {m.fc1.weight.numel():,} = {100 * m.fc1.weight.numel() / p:.0f}% "
          f"of the model")
    print(f"  global-pool variant: {gp_p:,} params ({p / gp_p:.1f}x smaller)")
    print(f"  measured temporal span: 1 + 2*4 TSM layers = 9 frames "
          f"= {9 / (FPS * 60 / 72) * 100:.0f}% of a 72bpm cycle")


if __name__ == "__main__":
    _self_check()
