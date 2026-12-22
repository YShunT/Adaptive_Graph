"""metrics.py：指標の定義と1年分の集計。"""

from __future__ import annotations

import numpy as np
import pytest

from adaptive_graph.data import split_origins
from adaptive_graph.metrics import HORIZONS, MetricAccumulator, YearRecorder


def test_metric_values():
    acc = MetricAccumulator()
    prediction = np.array([[1.0, 2.0, 5.0, 9.0]])
    target = np.array([[2.0, 2.0, 0.0, 1.0]])
    observed = np.array([[True, True, True, False]])  # 最後は観測なしなので使わない
    acc.update(prediction, target, observed)
    r = acc.result()
    assert r["observed_count"] == 3
    assert r["MAE"] == pytest.approx((1 + 0 + 5) / 3)
    assert r["RMSE"] == pytest.approx(((1 + 0 + 25) / 3) ** 0.5)
    assert r["mape_count"] == 2  # 正解が 0 の所は MAPE に入れない
    assert r["MAPE"] == pytest.approx(100 * (0.5 + 0) / 2)


def test_merge_equals_single_pass():
    rng = np.random.default_rng(0)
    p, y = rng.normal(size=(2, 50)), rng.normal(size=(2, 50))
    m = rng.random((2, 50)) > 0.2
    whole, first, second = MetricAccumulator(), MetricAccumulator(), MetricAccumulator()
    whole.update(p, y, m)
    first.update(p[:1], y[:1], m[:1])
    second.update(p[1:], y[1:], m[1:])
    first.merge(second)
    for key, value in whole.result().items():
        assert first.result()[key] == pytest.approx(value)


def test_non_finite_prediction_is_rejected():
    acc = MetricAccumulator()
    with pytest.raises(ValueError):
        acc.update(np.array([np.nan]), np.array([1.0]), np.array([True]))


def test_year_recorder_cohorts_and_results(year_factory):
    data = year_factory(num_nodes=4, sensor_ids=np.array([1, 2, 3, 9]))
    recorder = YearRecorder(data, previous_ids=np.array([1, 2, 3]))
    np.testing.assert_array_equal(recorder.cohorts["new_to_previous"], [3])
    boundary = int(data.bounds[1])  # 区間の境目をまたぐ窓は評価しない
    assert not recorder.is_evaluated(boundary)

    origins = np.concatenate([split_origins(data, s) for s in ("train", "val", "test")])
    shape = (len(origins), data.num_nodes, 12)
    zeros = np.zeros(shape, dtype=np.float32)
    recorder.add(origins, zeros + 1, zeros, np.ones(shape, dtype=bool))
    result = recorder.result()
    for cohort in ("all", "new_to_previous"):
        for split in ("train", "val", "test", "all_splits"):
            for h in HORIZONS:
                assert result["metrics"][cohort][split][str(h)]["MAE"] == pytest.approx(1.0)


def test_year_recorder_without_new_sensors(year_factory):
    data = year_factory(num_nodes=3, sensor_ids=np.array([1, 2, 3]))
    recorder = YearRecorder(data, previous_ids=np.array([1, 2, 3, 4]))
    assert "new_to_previous" not in recorder.cohorts
