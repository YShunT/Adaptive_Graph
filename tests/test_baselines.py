"""baselines：手法ごとのファイルの部品と、標準化の物差しの選び方。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from adaptive_graph.model import Predictor
from baselines.common import training_subset
from baselines.eac import EACModel
from baselines.run import METHODS, learn_year, model_scaler
from baselines.st_ttc import SpectralCalibrator
from baselines.trafficstream import ewc_penalty, select_trafficstream_nodes


def test_methods_are_the_seven_baselines_one_file_each():
    expected = ["online_an", "retrain", "st_ttc", "trafficstream", "eac", "online_nn", "pretrain"]
    assert list(METHODS) == expected
    for name, method in METHODS.items():
        assert type(method).__module__ == f"baselines.{name}"  # 手法ごとに1ファイル


def test_model_scaler_uses_the_year_the_model_was_trained():
    # その年に学習したモデルなら、その年の物差し（キャッシュのまま）
    assert model_scaler(Path("/nonexistent"), 2010, 2010) is None


def test_training_subset_keeps_only_center_targets(year_data):
    centers = np.array([0])
    subset = training_subset(year_data, centers, hops=1)
    assert subset is not None
    connected = (year_data.kernel[0] != 0) | (year_data.kernel[:, 0] != 0)
    np.testing.assert_array_equal(subset.sensor_ids, year_data.sensor_ids[connected])
    is_center = np.isin(subset.sensor_ids, year_data.sensor_ids[centers])
    assert not subset.observed[:, ~is_center].any()  # 中心以外の正解は使わない
    assert training_subset(year_data, np.array([], dtype=np.int64)) is None


def test_calibrator_starts_as_identity():
    prediction = torch.randn(2, 5, 12)
    torch.testing.assert_close(SpectralCalibrator(5)(prediction), prediction)


def test_eac_keeps_rows_of_known_sensors():
    model = EACModel(np.array([1, 2, 3]))
    rows = {s: model.U[i].detach().clone() for i, s in enumerate((1, 2, 3))}
    model.set_sensors(np.array([3, 9, 1]))
    torch.testing.assert_close(model.U[0].detach(), rows[3])
    torch.testing.assert_close(model.U[2].detach(), rows[1])
    assert model.U[1].abs().max() <= 0.1  # 新しいセンサは一様乱数
    model.set_sensors(np.array([2]))  # いなくなった後に戻ったセンサも、前の行を使う
    torch.testing.assert_close(model.U[0].detach(), rows[2])


def test_trafficstream_selects_new_sensors(year_factory):
    previous = year_factory(num_nodes=5, sensor_ids=np.arange(5), seed=1)
    data = year_factory(num_nodes=6, sensor_ids=np.arange(6), seed=2)
    selected = select_trafficstream_nodes(Predictor(), previous, data, ratio=0.2)
    assert 5 in selected  # 新しいセンサは必ず入る
    assert len(selected) <= 1 + 2 * 1


def test_ewc_penalty_is_zero_at_anchor(year_data):
    predictor = Predictor()
    penalty = ewc_penalty(predictor, year_data, batch_size=64, weight=1.0)
    assert float(penalty()) == 0.0


def test_pretrain_method_does_not_learn(year_data):
    model = Predictor()
    cfg = {"yearly": None}
    same, info = learn_year("pretrain", model, year_data, year_data, None, cfg, print, "t")
    assert same is model and info is None
