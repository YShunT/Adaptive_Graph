"""What the baselines share: training settings, the base class, training on chosen sensors.

Each baseline is one module of this package with one subclass of
:class:`Method`. The flow of a year (predict train and val, train at the end
of val, predict test) is in :mod:`baselines.run`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from adaptive_graph.data import INPUT_LENGTH, YearData, normalize_adjacency
from adaptive_graph.metrics import YearRecorder
from adaptive_graph.model import Predictor
from adaptive_graph.train import Log, fit, predict

# Training of the predictor (same as the proposed method's pretraining). Values follow
# the official model_config in EvoXXLTraffic benchmark_release/manifests.
TRAINING = {"optimizer": "adamw", "lr": 0.03, "batch_size": 128, "patience": 5, "loss": "mse"}

Previous = SimpleNamespace | YearData  # the previous year: only sensor_ids unless needed


class Method:
    """A baseline. Subclasses set ``name``, ``config``, and :meth:`learn`.

    ``config`` holds ``pretrain`` (training in the first year; ``TRAINING`` if
    omitted), ``yearly`` (training every year; ``None``: never), and settings
    specific to the method. It is saved to ``config.json``.
    """

    name: str = ""
    help: str = ""
    config: dict = {}
    keeps_previous_year = False  # True: learn() needs the previous year's data, not only its IDs

    def build(self, sensor_ids: np.ndarray, cfg: dict) -> nn.Module:
        """Return the model at initialization (the predictor by default)."""
        return Predictor(dropout=cfg["pretrain"].get("dropout", 0.0))

    def start_year(self, model: nn.Module, data: YearData) -> None:
        """Prepare the model for the sensors of a new year (nothing by default)."""

    def learn(
        self,
        model: nn.Module,
        previous: Previous,
        data: YearData,
        rng: np.random.Generator,
        cfg: dict,
        log: Log,
        tag: str,
    ) -> tuple[nn.Module, dict | None]:
        """Train at the end of the val split. Called only if ``cfg["yearly"]`` is set.

        Args:
            model: Current model.
            previous: Previous year.
            data: Current year, normalized with its own statistics.
            rng: Generator that shuffles the origins.
            cfg: Config of the method.
            log: Progress logger.
            tag: Label for the log lines.

        Returns:
            ``(trained model, record)``. The record is ``None`` if nothing was trained.
        """
        raise NotImplementedError

    def evaluate(
        self,
        model: nn.Module,
        data: YearData,
        recorder: YearRecorder,
        origins: np.ndarray,
        cfg: dict,
    ) -> int | None:
        """Predict ``origins`` and add them to ``recorder``.

        Returns:
            Number of updates made while predicting, or ``None`` for methods
            that make none (the default).
        """
        recorder.add(origins, *predict(model, data, origins))
        return None


# ---------- Training on selected nodes only (Online-NN, TrafficStream) ----------
def training_subset(data: YearData, centers: np.ndarray, hops: int = 2) -> YearData | None:
    """Build data for training on the targets of ``centers`` only.

    The graph is the subgraph within ``hops`` hops of ``centers``.

    Args:
        data: Full year.
        centers: Indices of the nodes whose targets are used.
        hops: Neighborhood size.

    Returns:
        The subgraph data, or ``None`` if ``centers`` have no observed train target.
    """
    if not len(centers) or not data.observed[INPUT_LENGTH : data.bounds[1], centers].any():
        return None
    connected = (data.kernel != 0) | (data.kernel.T != 0)
    chosen = np.zeros(data.num_nodes, dtype=bool)
    chosen[centers] = True
    for _ in range(hops):
        chosen |= connected[chosen].any(0)
    nodes = np.flatnonzero(chosen)
    kernel = data.kernel[np.ix_(nodes, nodes)]
    device = data.x.device
    is_center = torch.from_numpy(np.isin(nodes, centers)).to(device)
    return replace(
        data,
        x=data.x[:, nodes],
        y=data.y[:, nodes],
        observed=data.observed[:, nodes] & is_center,
        adj=torch.from_numpy(normalize_adjacency(kernel)).to(device),
        kernel=kernel,
        sensor_ids=data.sensor_ids[nodes],
    )


def fit_on_sensors(
    model: nn.Module,
    data: YearData,
    centers: np.ndarray,
    rng: np.random.Generator,
    cfg: dict,
    log: Log,
    tag: str,
    make_penalty: Callable[[], Callable[[], torch.Tensor]] | None = None,
) -> tuple[nn.Module, dict | None]:
    """Train all parameters on the targets of ``centers``; early stopping uses all sensors.

    Args:
        model: Model to train.
        data: Current year.
        centers: Indices of the sensors whose targets are used.
        rng: Generator that shuffles the origins.
        cfg: Config of the method (``yearly`` is used).
        log: Progress logger.
        tag: Label for the log lines.
        make_penalty: Builds an extra loss term; called only if there is something to train.

    Returns:
        ``(model, record)``. The record is ``None`` if no sensor could be trained on.
    """
    subset = training_subset(data, centers)
    if subset is None:
        log(f"  [{tag}] {data.year}: 学習するセンサがないので、学習を飛ばす")
        return model, None
    penalty = make_penalty() if make_penalty is not None else None
    yearly = cfg["yearly"]
    info = fit(
        model, model.parameters(), data, rng, yearly, log, tag, train_data=subset, penalty=penalty
    )
    return model, {**info, "trained_sensors": len(centers)}
