"""テストで使う小さな人工データ。本物のデータは使わず、CPU だけで数秒で終わるようにする。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from adaptive_graph.data import YearData, normalize_adjacency


def make_year(
    num_nodes: int = 6,
    length: int = 400,
    seed: int = 0,
    sensor_ids: np.ndarray | None = None,
    year: int = 2010,
) -> YearData:
    """train・val・test を 60%・20%・20% に分けた、1年分の人工データ。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(length, num_nodes)).astype(np.float32)
    y = (np.abs(rng.normal(size=(length, num_nodes))) * 100).astype(np.float32)
    observed = rng.random((length, num_nodes)) > 0.1
    kernel = rng.random((num_nodes, num_nodes)).astype(np.float32)
    kernel[kernel < 0.5] = 0
    kernel = np.maximum(kernel, kernel.T)
    np.fill_diagonal(kernel, 1.0)
    ids = np.arange(100, 100 + num_nodes) if sensor_ids is None else np.asarray(sensor_ids)
    bounds = np.array([0, int(length * 0.6), int(length * 0.8), length])
    return YearData(
        year=year,
        x=torch.from_numpy(x),
        y=torch.from_numpy(y),
        observed=torch.from_numpy(observed),
        adj=torch.from_numpy(normalize_adjacency(kernel)),
        kernel=kernel,
        sensor_ids=ids.astype(np.int64),
        bounds=bounds,
    )


@pytest.fixture
def year_data() -> YearData:
    return make_year()


@pytest.fixture
def year_factory():
    """make_year そのもの。センサ数や観測所IDを変えたデータを作るときに使う。"""
    return make_year


@pytest.fixture
def online_cfg() -> dict:
    """逐次更新の設定を、人工データの長さに合わせて小さくしたもの（バッファは50窓）。"""
    return {"lr": 1e-3, "loss": "mae", "replay_size": 4, "buffer_size": 50}
