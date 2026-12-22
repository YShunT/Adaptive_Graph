"""TrafficStream: retrain on new sensors and on sensors whose features changed, with EWC.

Ported from EvoXXLTraffic's public code (benchmark_v2). Every year, train on
the new sensors, the 5% of existing sensors whose feature distribution
changed most, and the 5% that changed least (replay), with an EWC penalty
that keeps the weights near the previous year's.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import torch
from torch import nn

from adaptive_graph.data import INPUT_LENGTH, YearData, split_origins, windows
from adaptive_graph.metrics import SLOTS_PER_DAY
from adaptive_graph.model import Predictor
from adaptive_graph.train import masked_loss

from .common import TRAINING, Method, fit_on_sensors


class TrafficStream(Method):
    """TrafficStream (Chen et al., IJCAI 2021), as in EvoXXLTraffic."""

    name = "trafficstream"
    help = (
        "train with EWC on new sensors plus the 5%% of sensors whose "
        "distribution changed most and the 5%% that changed least."
    )
    config = {
        "pretrain": {**TRAINING, "lr": 0.01, "batch_size": 64},
        "yearly": {**TRAINING, "lr": 0.01, "batch_size": 64},
        "ewc_weight": 1e-4,
        "select_ratio": 0.05,
    }
    keeps_previous_year = True  # the selection compares the two years' features

    def learn(self, model, previous, data, rng, cfg, log, tag):
        """Train on the selected sensors with the EWC penalty."""
        centers = select_trafficstream_nodes(model, previous, data, cfg["select_ratio"])

        def make_penalty():
            return ewc_penalty(model, data, cfg["yearly"]["batch_size"], cfg["ewc_weight"])

        return fit_on_sensors(model, data, centers, rng, cfg, log, tag, make_penalty)


@torch.no_grad()
def _train_features(predictor: Predictor, data: YearData) -> tuple[np.ndarray, np.ndarray]:
    """Compute features of non-overlapping windows in the last 7 days of the train split.

    Returns:
        Features ``[M, N, 12]`` and whether each input has an observation ``[M, N]``.
    """
    end = int(data.bounds[1])
    start = max(0, end - 7 * SLOTS_PER_DAY) + INPUT_LENGTH - 1
    origins = np.arange(start, end, INPUT_LENGTH)
    device = data.x.device
    offsets = torch.arange(-INPUT_LENGTH + 1, 1, device=device)
    predictor.eval()
    features, valid = [], []
    for j in range(0, len(origins), 32):
        steps = torch.as_tensor(origins[j : j + 32], device=device)[:, None] + offsets
        x = data.x[steps].transpose(1, 2).contiguous()
        features.append(predictor.feature(x, data.adj).cpu().numpy())
        valid.append(data.observed[steps].any(1).cpu().numpy())
    return np.concatenate(features), np.concatenate(valid)


def _js_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return the Jensen–Shannon distance between 10-bin histograms of ``a`` and ``b``.

    Each array is rescaled to [0, 1] before binning.
    """

    def histogram(v: np.ndarray) -> np.ndarray:
        span = float(v.max() - v.min())
        v = (v - v.min()) / span if span > 0 else np.zeros_like(v)
        h = np.histogram(v, bins=10, range=(0, 1))[0].astype(float)
        return h / h.sum()

    p, q = histogram(a), histogram(b)
    mid = (p + q) / 2

    def kl(r: np.ndarray) -> float:
        nz = r > 0
        return float((r[nz] * np.log(r[nz] / mid[nz])).sum())

    return max(0.0, 0.5 * (kl(p) + kl(q))) ** 0.5


def select_trafficstream_nodes(
    predictor: Predictor, previous: YearData, data: YearData, ratio: float = 0.05
) -> np.ndarray:
    """Select the nodes TrafficStream trains on.

    These are the new sensors, the ``ratio`` of existing sensors whose feature
    distribution changed most, and the ``ratio`` that changed least (replay).

    Args:
        predictor: Predictor that computes the features.
        previous: Previous year.
        data: Current year.
        ratio: Fraction of the current sensors selected at each end.

    Returns:
        Sorted node indices in ``data``.
    """
    old, old_valid = _train_features(predictor, previous)
    new, new_valid = _train_features(predictor, data)
    previous_index = {int(s): i for i, s in enumerate(previous.sensor_ids)}
    scored = []
    for j, s in enumerate(data.sensor_ids):
        i = previous_index.get(int(s))
        if i is None:
            continue
        a, b = old[old_valid[:, i], i], new[new_valid[:, j], j]
        if len(a) and len(b):
            distance = sum(_js_distance(a[:, f], b[:, f]) for f in range(a.shape[1]))
            scored.append((distance, int(s), j))
    ranked = [j for _, _, j in sorted(scored)]
    count = min(int(ratio * data.num_nodes), len(ranked))
    selected = set(np.flatnonzero(~np.isin(data.sensor_ids, previous.sensor_ids)).tolist())
    if count:
        selected.update(ranked[-count:])
        selected.update(ranked[:count])
    return np.array(sorted(selected), dtype=np.int64)


def ewc_penalty(
    predictor: nn.Module, data: YearData, batch_size: int, weight: float
) -> Callable[[], torch.Tensor]:
    """Build the EWC penalty ``(weight / 2) · Σ F · (θ − θ₀)²`` around the current weights.

    ``F`` is the sum of squared gradients over the year's train split.

    Args:
        predictor: Model whose current weights are the anchor ``θ₀``.
        data: Year that defines ``F``.
        batch_size: Batch size for the gradients.
        weight: Strength of the penalty.

    Returns:
        A function that computes the penalty for the current weights.
    """
    params = list(predictor.parameters())
    anchor = [p.detach().clone() for p in params]
    fisher = [torch.zeros_like(p) for p in params]
    origins = split_origins(data, "train")
    predictor.eval()
    for j in range(0, len(origins), batch_size):
        x, y, m = windows(data, origins[j : j + batch_size])
        loss = masked_loss(predictor(x, data.adj), y, m, "mse")
        if loss is not None:
            for f, g in zip(fisher, torch.autograd.grad(loss, params), strict=True):
                f += g.square()

    def penalty() -> torch.Tensor:
        terms = zip(fisher, params, anchor, strict=True)
        total = cast(torch.Tensor, sum((f * (p - a).square()).sum() for f, p, a in terms))
        return (weight / 2) * total

    return penalty
