"""Training loop with a full PER-epoch history for every axis this project reports."""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn


def warmup_cosine(epoch: int, warmup: int, total: int) -> float:
    """LR multiplier: linear warmup for `warmup` epochs, then cosine decay to ~0."""
    if warmup > 0 and epoch < warmup:
        return (epoch + 1) / warmup
    span = max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (epoch - warmup) / span)))


def count_macs(model: nn.Module, input_shape: tuple) -> int:
    """Multiply-accumulates for ONE forward pass, counted by forward hook on every
    Conv3d rather than by hand.
    """
    if input_shape[0] != 1:
        raise ValueError(f"count with batch 1 or the number is per-batch, got {input_shape}")
    total = [0]

    def hook(mod, inp, out):
        total[0] += out.numel() * mod.weight[0].numel()

    handles = [m.register_forward_hook(hook)
               for m in model.modules() if isinstance(m, (nn.Conv3d, nn.Conv2d))]
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(input_shape, device=device))
    for h in handles:
        h.remove()
    model.train(was_training)
    return total[0]


def fit(model, train_loader, eval_fn, max_epochs: int = 40, patience: int = 8,
        lr: float = 3e-4, weight_decay: float = 1e-4, warmup: int = 3,
        loss_fn=None, device=None, desc: str = "", splits=("train", "val", "test"),
        progress=None):
    """Train, recording every split's loss and MAE at every epoch."""
    if loss_fn is None:
        from physnet import neg_pearson_loss
        loss_fn = neg_pearson_loss
    device = device or next(model.parameters()).device

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: warmup_cosine(e, warmup, max_epochs))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history, best, best_epoch, best_state, stale = [], float("inf"), -1, None, 0
    for epoch in range(max_epochs):
        t0 = time.time()
        model.train()
        run_loss, n_batches = 0.0, 0
        for x, y, hr in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y, hr.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss += float(loss.detach())
            n_batches += 1
        train_seconds = time.time() - t0
        lr_now = opt.param_groups[0]["lr"]
        sched.step()

        row = {"epoch": epoch, "lr": lr_now,
               "train_batch_loss": run_loss / max(1, n_batches),
               "train_seconds": train_seconds}
        for split in splits:
            for k, v in eval_fn(model, split).items():
                row[f"{split}_{k}"] = v
        row["epoch_seconds"] = time.time() - t0
        if device.type == "cuda":
            row["peak_gpu_mb"] = torch.cuda.max_memory_allocated(device) / 1e6
        history.append(row)

        # selection: validation MAE only. Never row['test_MAE'].
        v = row.get("val_MAE", float("nan"))
        if v == v and v < best - 1e-4:          # v == v rejects NaN
            best, best_epoch, stale = v, epoch, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            stale += 1
        if progress is not None:
            progress.update(1)
            progress.set_postfix_str(
                f"{desc} ep{epoch} val={v:.2f} best={best:.2f}@{best_epoch}")
        if stale >= patience:
            break

    if best_state is None:
        # every epoch scored NaN (a collapsed constant output does this). Report it
        # rather than calling load_state_dict(None), which killed a whole grid once.
        print(f"    !! {desc}: validation never scored -- returning last weights")
    else:
        model.load_state_dict(best_state)
    return history, best_epoch


def run_axes(model, input_shape: tuple, history: list, best_epoch: int) -> dict:
    """The non-accuracy axes, collected per run."""
    epochs_run = len(history)
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "gmacs_per_window": count_macs(model, input_shape) / 1e9,
        "input_bytes": int(torch.zeros(input_shape).nbytes),
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "train_minutes": sum(r["train_seconds"] for r in history) / 60,
        "total_minutes": sum(r["epoch_seconds"] for r in history) / 60,
        "sec_per_epoch": sum(r["epoch_seconds"] for r in history) / max(1, epochs_run),
        "peak_gpu_mb": max((r.get("peak_gpu_mb", 0) for r in history), default=0),
        # if the best epoch IS the last epoch, the run was truncated, not converged.
        # This is exactly the defect that made the first grid's baseline look worse
        # than it was, and it was only caught by re-running the whole thing.
        "truncated": best_epoch == epochs_run - 1,
    }


def _self_check():
    # --- warmup_cosine ------------------------------------------------------
    m = [warmup_cosine(e, 3, 40) for e in range(40)]
    assert m[0] < m[1] < m[2], m[:3]                       # warmup rises
    assert abs(m[2] - 1.0) < 1e-9, m[2]                    # and reaches full LR
    assert all(a >= b - 1e-12 for a, b in zip(m[3:], m[4:]))  # then decays monotonically
    assert m[-1] < 0.02, m[-1]                             # to ~zero
    assert all(x >= 0 for x in m)
    assert warmup_cosine(0, 0, 10) == 1.0                  # no warmup is legal
    assert warmup_cosine(5, 5, 5) >= 0.0                   # total == warmup must not /0

    # --- count_macs ---------------------------------------------------------
    conv = nn.Sequential(nn.Conv3d(3, 32, 3, padding=1))
    # 32*160*32*32 outputs x (3*27) per output
    assert count_macs(conv, (1, 3, 160, 32, 32)) == 32 * 160 * 32 * 32 * 3 * 27

    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # not rsplit("/"):
    from physnet import PhysNet                                     # Windows uses "\"
    dense = count_macs(PhysNet(), (1, 3, 160, 32, 32)) / 1e9
    assert abs(dense - 4.105) < 0.01, dense      # matches validate.py's hand arithmetic
    sep = count_macs(PhysNet(separable=True), (1, 3, 160, 32, 32)) / 1e9
    assert sep < dense / 5, (dense, sep)
    try:
        count_macs(PhysNet(), (4, 3, 160, 32, 32))
    except ValueError:
        pass
    else:
        raise AssertionError("batch>1 must raise, or the MAC count is silently 4x")

    # --- fit ----------------------------------------------------------------
    torch.manual_seed(0)
    net = nn.Linear(4, 4)
    xs = [(torch.randn(2, 4), torch.randn(2, 4), torch.zeros(2)) for _ in range(3)]

    def sq_loss(p, y, hr):
        return ((p - y) ** 2).mean()

    # val MAE scripted to bottom out at epoch 2, then get worse forever
    curve = [5.0, 3.0, 1.0, 2.0, 4.0, 6.0, 7.0, 8.0, 9.0, 9.5]
    seen = {"epoch": 0}

    def ev(_model, split):
        e = seen["epoch"]
        return {"loss": 0.1 * e, "MAE": curve[min(e, len(curve) - 1)] if split == "val"
                else 100.0 + e}          # test is deliberately garbage that improves
                                         # nowhere near val's optimum: if selection
                                         # ever peeked at test, best_epoch would move

    def ev_wrapped(model, split):
        r = ev(model, split)
        if split == splits_order[-1]:
            seen["epoch"] += 1
        return r

    splits_order = ("val", "test")
    hist, best_ep = fit(net, xs, ev_wrapped, max_epochs=10, patience=3, warmup=2,
                        loss_fn=sq_loss, splits=splits_order, device=torch.device("cpu"))
    assert best_ep == 2, best_ep
    assert len(hist) == 6, (len(hist), "patience 3 after epoch 2 -> stop at epoch 5")
    assert hist[0]["lr"] < hist[1]["lr"], "warmup must raise LR across the first epochs"
    assert "test_MAE" in hist[0] and "val_MAE" in hist[0]
    assert all("train_seconds" in r and "epoch_seconds" in r for r in hist)

    # an all-NaN validation must not crash and must not claim a best epoch
    def ev_nan(_model, split):
        return {"loss": float("nan"), "MAE": float("nan")}

    h2, be2 = fit(nn.Linear(4, 4), xs, ev_nan, max_epochs=4, patience=2, warmup=1,
                  loss_fn=sq_loss, splits=("val",), device=torch.device("cpu"))
    assert be2 == -1 and len(h2) == 2, (be2, len(h2))

    # --- run_axes -----------------------------------------------------------
    ax = run_axes(PhysNet(), (1, 3, 160, 32, 32), hist, best_ep)
    assert ax["params"] == 279809 and abs(ax["gmacs_per_window"] - 4.105) < 0.01
    assert ax["truncated"] is False, "best at epoch 2 of 6 is converged, not truncated"
    assert run_axes(PhysNet(), (1, 3, 160, 32, 32), hist[:3], 2)["truncated"] is True

    print("train.py self-check passed")


if __name__ == "__main__":
    _self_check()
