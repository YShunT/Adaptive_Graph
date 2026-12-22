"""Online-AN: every year, retrain on all sensors, starting from the previous year's model."""

from __future__ import annotations

from adaptive_graph.train import fit

from .common import TRAINING, Method


class OnlineAN(Method):
    """Online-AN (EvoXXLTraffic)."""

    name = "online_an"
    help = "retrain on all sensors, starting from the previous year's model."
    config = {"yearly": TRAINING}

    def learn(self, model, previous, data, rng, cfg, log, tag):
        """Train all parameters on all sensors, from the current weights."""
        return model, fit(model, model.parameters(), data, rng, cfg["yearly"], log, tag)
