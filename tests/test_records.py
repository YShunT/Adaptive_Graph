"""records.py：metrics.json の中身。"""

from __future__ import annotations

import json

import pytest

from adaptive_graph.records import write_metrics


def fake_result(seed: int, mae: float, new_count: int = 4) -> dict:
    def split(value: float, count: int) -> dict:
        entry = {"MAE": value, "RMSE": value, "MAPE": value}
        return {"12": {**entry, "observed_count": count, "mape_count": count}}

    metrics = {
        "all": {s: split(mae, 10) for s in ("train", "val", "test")},
        "new_to_previous": {s: split(mae + 1, new_count) for s in ("train", "val", "test")},
    }
    return {"seed": seed, "years": [{"year": 2002, "metrics": metrics}]}


def write_results(out, results) -> None:
    (out / "results").mkdir(parents=True)
    for r in results:
        (out / "results" / f"seed{r['seed']}.json").write_text(json.dumps(r))


def test_metrics_pool_groups_and_seeds(tmp_path):
    write_results(tmp_path, [fake_result(42, 10.0), fake_result(43, 11.0)])
    m = write_metrics(tmp_path)
    assert json.loads((tmp_path / "metrics.json").read_text()) == m
    assert set(m["seeds"]) == {"42", "43"}
    seed = m["seeds"]["42"]["test"]
    assert seed["all"]["MAE"] == pytest.approx(10.0)
    assert seed["new"]["MAE"] == pytest.approx(11.0)
    # 既存 = 全体 − 新規：(10·10 − 11·4) / 6
    assert seed["existing"]["MAE"] == pytest.approx((100 - 44) / 6)
    assert m["mean"]["all_splits"]["all"]["MAE"] == pytest.approx(10.5)
    assert m["std"]["all_splits"]["all"]["MAE"] == pytest.approx(0.5**0.5)


def test_metrics_without_new_sensors(tmp_path):
    write_results(tmp_path, [fake_result(42, 10.0, new_count=0)])
    m = write_metrics(tmp_path)
    assert m["seeds"]["42"]["test"]["new"]["MAE"] is None
    assert m["seeds"]["42"]["test"]["existing"]["MAE"] == pytest.approx(10.0)
    assert m["std"]["test"]["all"]["MAE"] is None  # 1シードでは標準偏差なし
