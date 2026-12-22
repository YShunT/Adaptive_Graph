"""Retrain: every year, train a new predictor on all sensors from scratch."""

from __future__ import annotations

from adaptive_graph.model import Predictor
from adaptive_graph.train import fit

from .common import TRAINING, Method


class Retrain(Method):
    """Retrain (EvoXXLTraffic)."""

    name = "retrain"
    help = "retrain on all sensors from scratch."
    config = {"yearly": TRAINING}

    def learn(self, model, previous, data, rng, cfg, log, tag):
        """Replace the model with a new predictor and train it on all sensors."""
        model = Predictor().to(data.x.device)
        return model, fit(model, model.parameters(), data, rng, cfg["yearly"], log, tag)
