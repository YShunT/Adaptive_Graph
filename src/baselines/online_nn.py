"""Online-NN: every year, train on the targets of new sensors, starting from the previous model."""

from __future__ import annotations

import numpy as np

from .common import TRAINING, Method, fit_on_sensors


class OnlineNN(Method):
    """Online-NN (EvoXXLTraffic).

    The graph for training is the subgraph within 2 hops of the new sensors;
    only the new sensors' targets enter the loss.
    """

    name = "online_nn"
    help = (
        "train on the targets of new sensors (and their 2-hop neighbors), "
        "starting from the previous year's model."
    )
    config = {
        "pretrain": {**TRAINING, "lr": 0.01},
        "yearly": {**TRAINING, "lr": 0.01},
    }

    def learn(self, model, previous, data, rng, cfg, log, tag):
        """Train on the sensors that were not there in the previous year."""
        centers = np.flatnonzero(~np.isin(data.sensor_ids, previous.sensor_ids))
        return fit_on_sensors(model, data, centers, rng, cfg, log, tag)
