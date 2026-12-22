"""Pretrain: train in the first year only, and never again."""

from __future__ import annotations

from .common import TRAINING, Method


class Pretrain(Method):
    """Pretrain (EvoXXLTraffic). The first year's training uses dropout 0.1."""

    name = "pretrain"
    help = "never train after the first year."
    config = {"pretrain": {**TRAINING, "lr": 0.01, "dropout": 0.1}, "yearly": None}

    def learn(self, model, previous, data, rng, cfg, log, tag):
        """Never called (``yearly`` is ``None``)."""
        return model, None
