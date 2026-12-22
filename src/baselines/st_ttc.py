"""ST-TTC: retrain from scratch every year, plus a calibrator updated every 5 minutes.

Ported from EvoXXLTraffic's public code (benchmark_v2). The calibrator scales
the amplitude and shifts the phase of the prediction's frequency components,
per node and band, and is updated once per arriving target.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from adaptive_graph.data import OUTPUT_LENGTH, YearData
from adaptive_graph.metrics import YearRecorder
from adaptive_graph.model import Predictor
from adaptive_graph.train import fit, masked_loss, predict

from .common import TRAINING, Method

# Calibrator (EvoXXLTraffic settings)
CALIBRATION = {"lr": 1e-4, "groups": 4}


class STTTC(Method):
    """ST-TTC (Chen and Liang, NeurIPS 2025), as in EvoXXLTraffic."""

    name = "st_ttc"
    help = "as retrain, plus a per-node frequency calibrator updated every 5 minutes."
    config = {"yearly": TRAINING, "calibration": CALIBRATION}

    def learn(self, model, previous, data, rng, cfg, log, tag):
        """Replace the model with a new predictor and train it on all sensors (as Retrain)."""
        model = Predictor().to(data.x.device)
        return model, fit(model, model.parameters(), data, rng, cfg["yearly"], log, tag)

    def evaluate(self, model, data, recorder, origins, cfg):
        """Predict in time order while updating a new calibrator."""
        return run_calibrated(model, data, recorder, origins, cfg["calibration"])


class SpectralCalibrator(nn.Module):
    """Calibrate the frequencies of a 12-step prediction in ``groups`` bands.

    For each node and band, the amplitude is scaled by ``1 + a`` and the
    phase is shifted by ``p``. Both start at zero (identity).

    Args:
        num_nodes: Number of nodes.
        groups: Number of frequency bands.
    """

    def __init__(self, num_nodes: int, groups: int = 4) -> None:
        super().__init__()
        self.groups = groups
        self.amplitude = nn.Parameter(torch.zeros(groups, num_nodes, 1))
        self.phase = nn.Parameter(torch.zeros(groups, num_nodes, 1))

    def forward(self, prediction: torch.Tensor) -> torch.Tensor:
        """Calibrate a prediction of shape ``[B, N, 12]``."""
        length = prediction.shape[-1]
        bins = length // 2 + 1
        size = max(1, bins // self.groups)
        group = torch.arange(bins, device=prediction.device).div(size, rounding_mode="floor")
        group = group.clamp(max=self.groups - 1)
        a = self.amplitude[group, :, 0].T  # [N, bins]
        p = self.phase[group, :, 0].T
        spectrum = torch.fft.rfft(prediction, dim=-1)
        amplitude = spectrum.abs() * (1 + a)
        rotated = amplitude * torch.exp(1j * (spectrum.angle() + p))
        return torch.fft.irfft(rotated, n=length, dim=-1)


def run_calibrated(
    predictor: nn.Module,
    data: YearData,
    recorder: YearRecorder,
    origins: np.ndarray,
    cfg: dict,
) -> int:
    """Predict ``origins`` in time order, updating a calibrator once per arriving target.

    The predictor stays fixed and the calibrator starts at the identity.

    Args:
        predictor: Fixed predictor.
        data: Year to predict.
        recorder: Receives the calibrated predictions.
        origins: Origins in time order.
        cfg: ``lr`` and ``groups``.

    Returns:
        Number of calibrator updates.
    """
    # The predictor does not change, so its predictions can be computed in bulk
    base, target, observed = predict(predictor, data, origins)
    device = data.x.device
    base_t, target_t, observed_t = (
        torch.from_numpy(a).to(device) for a in (base, target, observed)
    )
    calibrator = SpectralCalibrator(data.num_nodes, cfg["groups"]).to(device)
    optimizer = torch.optim.Adam(calibrator.parameters(), lr=cfg["lr"])
    calibrated = np.empty_like(base)
    arrived = updates = 0
    for i, o in enumerate(origins):
        while origins[arrived] + OUTPUT_LENGTH <= o:
            j = slice(arrived, arrived + 1)
            loss = masked_loss(calibrator(base_t[j]), target_t[j], observed_t[j], "mse")
            if loss is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                updates += 1
            arrived += 1
        with torch.no_grad():
            calibrated[i] = calibrator(base_t[i : i + 1])[0].cpu().numpy()
    recorder.add(origins, calibrated, target, observed)
    return updates
