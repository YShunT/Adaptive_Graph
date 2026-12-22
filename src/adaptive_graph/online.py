"""Online processing of one year: predict in time order while updating ``E`` and the MLP.

At every 5-minute step, without pauses:

1. Windows whose 12-step target has fully arrived enter a buffer that holds
   the latest ``buffer_size`` windows (one week, 2,016 windows).
2. One update of ``E`` and the shared MLP is made on ``replay_size`` windows
   drawn from the buffer.
3. The next 12 steps are predicted with the updated parameters.

The predictor is never updated.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch

from .data import OUTPUT_LENGTH, YearData, all_origins, windows
from .metrics import YearRecorder
from .model import AdaptiveGraphModel
from .train import masked_loss, predict


class RecentBuffer:
    """Sliding window over the latest ``capacity`` windows, stored as their origins.

    Args:
        capacity: Number of windows kept.
        rng: Generator for sampling.
    """

    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        self.capacity, self.rng = capacity, rng
        self.items: list[int] = []

    def __len__(self) -> int:
        return len(self.items)

    def add(self, origin: int) -> None:
        """Append a window and drop the oldest one if the buffer is full."""
        self.items.append(origin)
        if len(self.items) > self.capacity:
            del self.items[0]

    def sample(self, k: int) -> np.ndarray:
        """Draw up to ``k`` distinct origins."""
        idx = self.rng.choice(len(self.items), size=min(k, len(self.items)), replace=False)
        return np.array([self.items[i] for i in idx], dtype=np.int64)


def run_online_year(
    model: AdaptiveGraphModel,
    data: YearData,
    recorder: YearRecorder,
    rng: np.random.Generator,
    cfg: dict,
) -> dict:
    """Process one year and add its predictions to ``recorder``.

    Args:
        model: Model whose ``E`` and shared MLP are updated.
        data: Year to process.
        recorder: Receives the predictions of the evaluated origins.
        rng: Generator for sampling from the buffer.
        cfg: ``lr``, ``loss``, ``replay_size``, and ``buffer_size``.

    Returns:
        The number of updates and steps, and the time taken.
    """
    buffer = RecentBuffer(cfg["buffer_size"], rng)
    waiting: deque[int] = deque()  # origins whose target has not fully arrived
    optimizer = torch.optim.Adam(model.train_only(model.adaptive_parameters()), lr=cfg["lr"])
    stats: dict[str, float] = {"updates": 0, "steps": 0}
    tic = time.time()

    for o in map(int, all_origins(data)):
        while waiting and waiting[0] + OUTPUT_LENGTH <= o:
            buffer.add(waiting.popleft())

        if len(buffer):
            x, y, m = windows(data, buffer.sample(cfg["replay_size"]))
            model.train()
            loss = masked_loss(model(x, data.adj), y, m, cfg["loss"])
            if loss is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                stats["updates"] += 1

        if recorder.is_evaluated(o):
            origin = np.array([o], dtype=np.int64)
            recorder.add(origin, *predict(model, data, origin))
        waiting.append(o)
        stats["steps"] += 1
    stats["seconds"] = time.time() - tic
    return stats
