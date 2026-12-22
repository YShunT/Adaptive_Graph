"""Loading EvoXXLTraffic ``caches/``, input normalization, and window slicing.

Windows and splits follow EvoXXLTraffic benchmark_v2 (``split_origins`` and
``window_batch``). An *origin* is the last time step of an input window: the
input of origin ``o`` covers ``[o - 11, o]`` and its target covers
``[o + 1, o + 12]``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

INPUT_LENGTH = 12
OUTPUT_LENGTH = 12
SPLITS = ("train", "val", "test")


@dataclass
class Scaler:
    """Mean and standard deviation shared by all nodes (from one year's train split)."""

    mean: float
    std: float


@dataclass
class YearData:
    """One year of data. Tensors live on the target device; everything else on the CPU."""

    year: int
    x: torch.Tensor  # [T, N] normalized input
    y: torch.Tensor  # [T, N] target in original units (vehicles per 5 min)
    observed: torch.Tensor  # [T, N] bool, whether the target was observed
    adj: torch.Tensor  # [N, N] row-normalized distance graph A
    kernel: np.ndarray  # [N, N] Gaussian distance kernel before normalization
    sensor_ids: np.ndarray  # [N] station IDs
    bounds: np.ndarray  # [0, end of train, end of val, T]

    @property
    def num_nodes(self) -> int:
        """Number of sensors in this year."""
        return len(self.sensor_ids)


def read_scaler(cache_dir: Path, year: int) -> Scaler:
    """Return the mean and standard deviation of ``year``'s train split."""
    with np.load(cache_dir / str(year) / "data.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
    return Scaler(float(meta["scaler_mean"]), float(meta["scaler_std"]))


def normalize_adjacency(kernel: np.ndarray) -> np.ndarray:
    """Row-normalize a kernel. Rows without any neighbor stay zero."""
    return (kernel / (kernel.sum(1, keepdims=True) + 1e-6)).astype(np.float32)


def load_year(
    cache_dir: Path,
    year: int,
    scaler: Scaler | None,
    device: torch.device,
    limit_slots: int | None = None,
) -> YearData:
    """Load one year, normalize its input, and move it to ``device``.

    The cached ``x`` is normalized with the same year's train statistics and
    forward-filled with the last observation.

    Args:
        cache_dir: Directory that holds one subdirectory per year.
        year: Year to load.
        scaler: Statistics to normalize with. ``None`` keeps the cached ``x``
            (the year's own statistics). Otherwise ``x`` is renormalized, and
            slots never observed so far, which the cache fills with the yearly
            mean, are set to the shared mean (zero after normalization).
        device: Device for the tensors.
        limit_slots: For quick checks only: keep the first ``limit_slots``
            slots and shrink the split bounds proportionally.

    Returns:
        The loaded year.

    Raises:
        ValueError: If the graph and data disagree on the station order, or
            the window lengths are not 12.
    """
    with np.load(cache_dir / str(year) / "data.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        x_year = z["x"].astype(np.float64)
        y = z["y"].astype(np.float32)
        observed = z["observed"].astype(bool)
        available = z["available"].astype(bool)
        ids = z["sensor_ids"].astype(np.int64)
        bounds = z["bounds"].astype(np.int64)
    with np.load(cache_dir / str(year) / "graph.npz", allow_pickle=False) as g:
        kernel = g["x"].astype(np.float32)
        if not np.array_equal(g["sensor_ids"].astype(np.int64), ids):
            raise ValueError(f"{year}: graph と data の観測所IDの順序が違う")
    if meta["input_length"] != INPUT_LENGTH or meta["output_length"] != OUTPUT_LENGTH:
        raise ValueError(f"{year}: 入力長・出力長が12ではない")

    if scaler is None:
        x = x_year.astype(np.float32)
    else:
        raw = x_year * float(meta["scaler_std"]) + float(meta["scaler_mean"])
        seen = np.logical_or.accumulate(available, axis=0)
        raw = np.where(seen, raw, scaler.mean)
        x = ((raw - scaler.mean) / scaler.std).astype(np.float32)

    if limit_slots is not None:  # quick checks: keep the head and rescale the split bounds
        total = len(y)
        x, y, observed = x[:limit_slots], y[:limit_slots], observed[:limit_slots]
        bounds = np.array(
            [
                0,
                int(limit_slots * bounds[1] / total),
                int(limit_slots * bounds[2] / total),
                limit_slots,
            ]
        )

    def to_device(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a).to(device)

    adj = normalize_adjacency(kernel)
    return YearData(
        year, to_device(x), to_device(y), to_device(observed), to_device(adj), kernel, ids, bounds
    )


def split_origins(data: YearData, split: str) -> np.ndarray:
    """Return origins whose input and target both lie inside ``split``.

    These origins are used for training and evaluation.
    """
    i = SPLITS.index(split)
    a, b = data.bounds[i : i + 2]
    return np.arange(a + INPUT_LENGTH - 1, b - OUTPUT_LENGTH, dtype=np.int64)


def all_origins(data: YearData) -> np.ndarray:
    """Return every origin processed online, including windows that cross a split boundary."""
    return np.arange(INPUT_LENGTH - 1, len(data.y) - OUTPUT_LENGTH, dtype=np.int64)


def windows(
    data: YearData, origins: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice windows on the data's device.

    Args:
        data: Year to slice from.
        origins: Origins of the windows, shape ``[B]``.

    Returns:
        ``(input, target, observed)``, each of shape ``[B, N, 12]``.
    """
    device = data.x.device
    o = torch.as_tensor(np.asarray(origins, dtype=np.int64), device=device)[:, None]
    xi = o + torch.arange(-INPUT_LENGTH + 1, 1, device=device)
    yi = o + torch.arange(1, OUTPUT_LENGTH + 1, device=device)
    x, y, m = (
        a[i].transpose(1, 2).contiguous()
        for a, i in ((data.x, xi), (data.y, yi), (data.observed, yi))
    )
    return x, y, m
