"""One arm x one fold, end to end: cache -> featurize -> fit -> per-epoch history."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eval_harness import (compute_metrics, hr_from_signal, ppg_sample_rate,
                          resample_to_frame_grid)
from frontend import temporal_normalize
from physnet import PhysNet, neg_pearson_loss, spectral_loss
from train import fit, run_axes

FPS = 30.0
# The train curve is scored on a fixed 160-window subsample to keep epochs fast;
# raise it if the curve looks noisy.
TRAIN_EVAL_N = 160


def load_cache(npz_paths, progress=None, field: str = "rois"):
    """path -> (rois, ppg_on_frame_grid, gt_hr). Decompress once, not per epoch."""
    cache = {}
    it = progress(npz_paths) if progress else npz_paths
    for p in it:
        d = np.load(p)
        rois = d[field].copy()
        ppg = d["ppg"].astype(np.float32)
        T = rois.shape[1] if field == "rois" else rois.shape[0]
        cache[p] = (rois,
                    resample_to_frame_grid(ppg, T, FPS),
                    hr_from_signal(ppg, ppg_sample_rate(len(ppg), T, FPS)))
    return cache


def featurize(rois, mode: str, n_patches: int) -> np.ndarray:
    """(>=n, T, 32, 32, 3) uint8 -> (3*n, T, 32, 32) float32, patches on channels."""
    if mode in ("tscan", "tscan_tn"):
        # imported here so notebooks that never train TS-CAN need not embed competitors.py
        from competitors import TSCAN_SIZE, tscan_featurize
        x = tscan_featurize(rois)
        if mode == "tscan_tn":
            idx = (np.arange(TSCAN_SIZE) * rois.shape[1] / TSCAN_SIZE).astype(int)
            x[3:] = np.transpose(temporal_normalize(rois[:, idx][:, :, idx]), (3, 0, 1, 2))
        return x
    if n_patches > rois.shape[0]:
        raise ValueError(f"asked for {n_patches} patches, window holds {rois.shape[0]}")
    chans = []
    for i in range(n_patches):
        roi = rois[i]
        x = temporal_normalize(roi) if mode == "tn" else roi.astype(np.float32) / 255.0
        chans.append(np.transpose(x, (3, 0, 1, 2)))
    return np.concatenate(chans, axis=0).astype(np.float32)


def diff_label(ppg: np.ndarray) -> np.ndarray:
    """First difference of the pulse, standardised: TS-can's training target. Its motion
    branch sees frame differences, so the reference trains it on the pulse derivative.
    HR is unaffected -- a signal and its derivative peak at the same frequency.
    """
    d = np.diff(ppg, append=ppg[-1:]).astype(np.float32)
    return (d - d.mean()) / (d.std() + 1e-8)


class WindowDS(Dataset):
    def __init__(self, cache, paths, mode, n_patches, label="ppg"):
        self.cache, self.paths, self.mode, self.n = cache, paths, mode, n_patches
        self.label = label

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rois, ppg, hr = self.cache[self.paths[i]]
        if self.label == "diff":
            ppg = diff_label(ppg)
        return featurize(rois, self.mode, self.n), ppg, np.float32(hr)


def collate(batch):
    return (torch.stack([torch.from_numpy(x) for x, _, _ in batch]),
            torch.stack([torch.from_numpy(p) for _, p, _ in batch]),
            torch.tensor([h for _, _, h in batch]))


def make_loss(lambda_spectral: float = 0.0):
    """neg-Pearson on the waveform, optionally plus cross-entropy on the spectrum."""
    def loss_fn(pred, y, hr):
        loss = neg_pearson_loss(pred, y)
        if lambda_spectral:
            loss = loss + lambda_spectral * spectral_loss(pred, hr, FPS)
        return loss
    return loss_fn


def make_eval_fn(cache, split_paths, mode, n_patches, loss_fn, device, batch=32,
                 label="ppg"):
    """eval_fn(model, split) -> {'loss', 'MAE', 'RMSE', 'Pearson_r', 'null_MAE', ...}."""
    loaders = {s: DataLoader(WindowDS(cache, p, mode, n_patches, label), batch_size=batch,
                             collate_fn=collate)
               for s, p in split_paths.items()}
    gt = {s: [cache[p][2] for p in paths] for s, paths in split_paths.items()}

    @torch.no_grad()
    def eval_fn(model, split):
        model.eval()
        preds, losses = [], []
        for x, y, hr in loaders[split]:
            wave = model(x.to(device))
            losses.append(float(loss_fn(wave, y.to(device), hr.to(device))))
            preds.extend(hr_from_signal(w, FPS) for w in wave.cpu().numpy())
        m = compute_metrics(preds, gt[split])
        m["loss"] = float(np.mean(losses)) if losses else float("nan")
        return m

    return eval_fn


def run_arm(cache, splits: dict, mode: str, n_patches: int, dilations, separable: bool,
            lambda_spectral: float = 0.0, seed: int = 0, batch: int = 8,
            device=None, desc: str = "", progress=None, model=None, label: str = "ppg",
            **fit_kw) -> dict:
    """Train one configuration on one fold. Returns metrics + axes + full history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # the train curve is drawn on a fixed subsample; the train loader sees everything
    rng = np.random.default_rng(seed)
    train_paths = splits["train"]
    sub = list(rng.permutation(train_paths)[:min(TRAIN_EVAL_N, len(train_paths))])
    eval_paths = {"train": sub, "val": splits["val"], "test": splits["test"]}

    loss_fn = make_loss(lambda_spectral)
    if model is None:
        model = PhysNet(in_ch=3 * n_patches, dilations=dilations, separable=separable)
    model = model.to(device)
    train_loader = DataLoader(WindowDS(cache, train_paths, mode, n_patches, label),
                              batch_size=batch, shuffle=True, collate_fn=collate,
                              drop_last=True)
    eval_fn = make_eval_fn(cache, eval_paths, mode, n_patches, loss_fn, device, label=label)

    history, best_epoch = fit(model, train_loader, eval_fn, loss_fn=loss_fn,
                              device=device, desc=desc, progress=progress, **fit_kw)

    x0 = featurize(cache[train_paths[0]][0], mode, n_patches)
    out = dict(eval_fn(model, "test"))          # best-val weights are loaded by fit
    out.update(run_axes(model, (1,) + x0.shape, history, best_epoch))
    out.update({"mode": mode, "patches": n_patches, "dilations": list(dilations or ()),
                "separable": separable, "lambda_spectral": lambda_spectral,
                "seed": seed, "in_ch": x0.shape[0], "label": label,
                "val_MAE": history[best_epoch]["val_MAE"] if best_epoch >= 0 else float("nan"),
                "history": history})
    return out


def _self_check():
    """Runs the whole path on synthetic windows -- no data, no GPU, a few seconds."""
    rng = np.random.default_rng(0)
    T = 64
    cache, paths = {}, []
    for s in range(6):
        for w in range(2):
            p = f"subj{s}_w{w}"
            t = np.arange(T) / FPS
            bpm = 60 + 10 * s
            wave = np.sin(2 * np.pi * (bpm / 60) * t).astype(np.float32)
            rois = (128 + 40 * wave[None, :, None, None, None]
                    + rng.normal(0, 2, (3, T, 32, 32, 3))).astype(np.uint8)
            cache[p] = (rois, wave, float(bpm))
            paths.append(p)

    assert featurize(cache[paths[0]][0], "tn", 3).shape == (9, T, 32, 32)
    assert featurize(cache[paths[0]][0], "raw", 1).shape == (3, T, 32, 32)
    try:
        featurize(cache[paths[0]][0], "raw", 4)
    except ValueError:
        pass
    else:
        raise AssertionError("asking for more patches than the window holds must raise")

    # tn must actually change the input, or 'clean' arms are silently raw arms
    assert not np.allclose(featurize(cache[paths[0]][0], "tn", 1),
                           featurize(cache[paths[0]][0], "raw", 1))

    # the spectral term must change the gradient, or lambda is a no-op
    pred = torch.randn(2, T, requires_grad=True)
    y, hr = torch.randn(2, T), torch.tensor([60.0, 90.0])
    g0 = torch.autograd.grad(make_loss(0.0)(pred, y, hr), pred)[0]
    g1 = torch.autograd.grad(make_loss(1.0)(pred, y, hr), pred)[0]
    assert not torch.allclose(g0, g1), "lambda_spectral had no effect on the gradient"

    splits = {"train": paths[:8], "val": paths[8:10], "test": paths[10:]}
    r = run_arm(cache, splits, "tn", 3, (1, 2, 3, 4), separable=True,
                lambda_spectral=0.5, max_epochs=2, patience=2, warmup=1, batch=2,
                device=torch.device("cpu"))
    assert len(r["history"]) == 2, len(r["history"])
    for split in ("train", "val", "test"):
        for k in ("loss", "MAE"):
            assert f"{split}_{k}" in r["history"][0], (split, k)
    assert r["params"] < 40000 and r["gmacs_per_window"] > 0
    assert r["in_ch"] == 9 and r["separable"] is True
    assert set(splits["test"]).isdisjoint(splits["train"]), "test leaked into train"

    # --- TS-CAN path: face crops in, same harness out ---------------------------
    from competitors import TSCAN
    face_cache = {p: ((128 + 40 * w[:, None, None, None]
                       + rng.normal(0, 2, (T, 64, 64, 3))).astype(np.uint8), w, h)
                  for p, (_, w, h) in cache.items()}
    from competitors import TSCAN_SIZE
    fx, fx_tn = (featurize(face_cache[paths[0]][0], m, 0) for m in ("tscan", "tscan_tn"))
    assert fx.shape == fx_tn.shape == (6, T, TSCAN_SIZE, TSCAN_SIZE)
    assert np.array_equal(fx[:3], fx_tn[:3]), "tscan_tn must leave the motion branch alone"
    assert not np.allclose(fx[3:], fx_tn[3:]), "tscan_tn must change the appearance branch"
    r = run_arm(face_cache, splits, "tscan", 0, None, separable=False, model=TSCAN(n_frames=T),
                max_epochs=1, patience=1, warmup=0, batch=2, device=torch.device("cpu"))
    assert 520_000 < r["params"] < 540_000 and r["in_ch"] == 6, (r["params"], r["in_ch"])

    # diff label: derivative of a sinusoid is a sinusoid at the same frequency
    t = np.arange(160) / FPS
    dl = diff_label(np.sin(2 * np.pi * 1.5 * t).astype(np.float32))
    assert abs(dl.mean()) < 1e-5 and abs(dl.std() - 1) < 1e-3
    assert abs(hr_from_signal(dl, FPS) - 90) < 3, hr_from_signal(dl, FPS)
    assert WindowDS(cache, paths, "tn", 3, "diff")[0][1].shape == (T,)

    print("experiment.py self-check passed")
    print(f"  (synthetic run: {r['params']:,} params, "
          f"{r['gmacs_per_window']:.3f} GMAC, {len(r['history'])} epochs logged)")


if __name__ == "__main__":
    _self_check()
