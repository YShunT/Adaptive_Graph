"""Batch training with early stopping, and prediction."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from .data import YearData, split_origins, windows
from .metrics import MetricAccumulator

Log = Callable[[str], None]


@torch.no_grad()
def predict(
    model: nn.Module, data: YearData, origins: np.ndarray, batch: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict without changing any parameter.

    Args:
        model: Model called as ``model(x, adj)``.
        data: Year to predict.
        origins: Origins to predict, shape ``[B]``.
        batch: Batch size. Kept small to save GPU memory; changing it only
            changes rounding errors.

    Returns:
        ``(prediction, target, observed)`` as CPU arrays of shape ``[B, N, 12]``.
    """
    model.eval()
    parts = []
    for j in range(0, len(origins), batch):
        x, y, m = windows(data, origins[j : j + batch])
        parts.append([t.cpu().numpy() for t in (model(x, data.adj), y, m)])
    prediction, target, observed = (np.concatenate(a) for a in zip(*parts, strict=True))
    return prediction, target, observed


def masked_loss(
    prediction: torch.Tensor, target: torch.Tensor, observed: torch.Tensor, kind: str
) -> torch.Tensor | None:
    """Compute the loss over observed targets only.

    Args:
        prediction: Predicted values.
        target: Targets, same shape as ``prediction``.
        observed: Boolean mask, same shape as ``prediction``.
        kind: ``"mse"`` or ``"mae"``.

    Returns:
        The loss, or ``None`` if nothing is observed.

    Raises:
        ValueError: If ``kind`` is unknown.
    """
    if not observed.any():
        return None
    if kind == "mse":
        return F.mse_loss(prediction[observed], target[observed])
    if kind == "mae":
        return (prediction[observed] - target[observed]).abs().mean()
    raise ValueError(f"損失の種類が不明：{kind}")


def fit(
    model: nn.Module,
    params: Iterable[torch.Tensor],
    data: YearData,
    rng: np.random.Generator,
    cfg: dict,
    log: Log,
    tag: str,
    train_data: YearData | None = None,
    penalty: Callable[[], torch.Tensor] | None = None,
) -> dict:
    """Train ``params`` on the train split with early stopping on the val MAE.

    The model is restored to the epoch with the best val MAE.

    Args:
        model: Model called as ``model(x, adj)``.
        params: Parameters to optimize.
        data: Year to train on. Early stopping always evaluates all of its nodes.
        rng: Generator that shuffles the origins.
        cfg: ``optimizer``, ``lr``, ``batch_size``, ``epochs``, ``patience``, and ``loss``.
        log: Progress logger.
        tag: Label for the log lines.
        train_data: Data for the training steps if they differ from ``data``,
            e.g. a subgraph of selected nodes (used by baselines).
        penalty: Extra term added to the training loss (used by baselines).

    Returns:
        ``best_val_MAE``, ``epochs``, and ``seconds``.

    Raises:
        RuntimeError: If the val MAE was never finite.
    """
    train_data = train_data or data
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    optimizer = optimizers[cfg["optimizer"]](params, lr=cfg["lr"])
    train, val = split_origins(data, "train"), split_origins(data, "val")
    best, best_state, stale = float("inf"), None, 0
    tic = time.time()
    epoch = 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        origins = rng.permutation(train)
        total, count = 0.0, 0
        for j in range(0, len(origins), cfg["batch_size"]):
            x, y, m = windows(train_data, origins[j : j + cfg["batch_size"]])
            loss = masked_loss(model(x, train_data.adj), y, m, cfg["loss"])
            if loss is None:
                continue
            if penalty is not None:
                loss = loss + penalty()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            n = int(m.sum())
            total += float(loss.detach()) * n
            count += n
        acc = MetricAccumulator()
        acc.update(*predict(model, data, val))
        score = acc.result()["MAE"]
        log(
            f"  [{tag}] {data.year} epoch {epoch}: "
            f"train_loss={total / max(count, 1):.3f} val_MAE={score:.3f}"
        )
        if score < best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    if best_state is None:
        raise RuntimeError(f"{data.year}: val 区間の MAE が一度も有効な値にならなかった")
    model.load_state_dict(best_state)
    return {"best_val_MAE": best, "epochs": epoch, "seconds": time.time() - tic}
