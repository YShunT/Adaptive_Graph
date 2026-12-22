"""EAC: freeze the first year's predictor and train only per-node prompts every year.

Ported from EvoXXLTraffic's public code (eac). The prompt ``U V`` is added to
the input of the first GCN; rows of ``U`` are kept per station ID.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from adaptive_graph.model import Predictor
from adaptive_graph.train import fit

from .common import TRAINING, Method


class EAC(Method):
    """EAC (Chen et al., 2025), as in EvoXXLTraffic."""

    name = "eac"
    help = "freeze the first year's predictor and train only per-node prompts."
    config = {
        "pretrain": {**TRAINING, "batch_size": 64},
        "yearly": {**TRAINING, "batch_size": 64},
    }

    def build(self, sensor_ids, cfg):
        """Return the predictor with prompts for the first year's sensors."""
        return EACModel(sensor_ids)

    def start_year(self, model, data):
        """Rebuild the prompts for the year's sensors."""
        model.set_sensors(data.sensor_ids)

    def learn(self, model, previous, data, rng, cfg, log, tag):
        """Freeze the predictor and train only the prompts."""
        model.predictor.requires_grad_(False)
        return model, fit(model, [model.U, model.V], data, rng, cfg["yearly"], log, tag)


class EACModel(nn.Module):
    """Predictor whose input gets a per-node low-rank prompt ``U V``.

    From the second year on, only ``U`` and ``V`` are trained.

    Args:
        sensor_ids: Station IDs of the first year.
        rank: Rank of the prompt.
        length: Input and output length.
    """

    def __init__(self, sensor_ids: np.ndarray, rank: int = 6, length: int = 12) -> None:
        super().__init__()
        self.predictor = Predictor(length)
        self.U = nn.Parameter(torch.empty(len(sensor_ids), rank).uniform_(-0.1, 0.1))
        self.V = nn.Parameter(torch.empty(rank, length).uniform_(-0.1, 0.1))
        self.sensor_ids = sensor_ids
        # station ID -> row of U (on the CPU), kept for sensors that disappear
        self.rows: dict[int, torch.Tensor] = {}

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Predict ``[B, N, 12]`` from the input ``[B, N, 12]`` with the prompt added."""
        p = self.predictor
        h = F.relu(p.gcn1(x + self.U @ self.V, adj))
        h = (
            p.gcn2(p.feature_conv(h), adj) + x
        )  # the residual adds back the input without the prompt
        return p.fc(F.gelu(h))

    def set_sensors(self, sensor_ids: np.ndarray) -> None:
        """Rebuild ``U`` for the current year's sensors.

        Known sensors keep their rows; new sensors get uniform values in [-0.1, 0.1].
        """
        current = self.U.detach().cpu().clone()
        self.rows.update({int(s): row for s, row in zip(self.sensor_ids, current, strict=True)})
        # fill on the CPU, then move to the device once
        u = torch.empty(len(sensor_ids), self.U.shape[1]).uniform_(-0.1, 0.1)
        for i, s in enumerate(sensor_ids):
            if int(s) in self.rows:
                u[i] = self.rows[int(s)]
        self.U = nn.Parameter(u.to(self.U.device))
        self.sensor_ids = sensor_ids
