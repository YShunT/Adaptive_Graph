"""data.py：区間の起点と窓の切り出し。"""

from __future__ import annotations

import numpy as np
import torch

from adaptive_graph.data import (
    INPUT_LENGTH,
    OUTPUT_LENGTH,
    all_origins,
    normalize_adjacency,
    split_origins,
    windows,
)


def test_split_origins_stay_inside_each_split(year_data):
    for i, split in enumerate(("train", "val", "test")):
        origins = split_origins(year_data, split)
        start, end = year_data.bounds[i], year_data.bounds[i + 1]
        assert origins[0] - INPUT_LENGTH + 1 == start  # 入力の最初が区間の最初
        assert origins[-1] + OUTPUT_LENGTH == end - 1  # 正解の最後が区間の最後
        assert np.all(np.diff(origins) == 1)


def test_all_origins_cover_whole_year(year_data):
    origins = all_origins(year_data)
    assert origins[0] == INPUT_LENGTH - 1
    assert origins[-1] + OUTPUT_LENGTH == len(year_data.y) - 1


def test_windows_align_input_and_target(year_data):
    o = 100
    x, y, m = windows(year_data, np.array([o]))
    assert x.shape == y.shape == m.shape == (1, year_data.num_nodes, 12)
    torch.testing.assert_close(x[0, :, -1], year_data.x[o])  # 入力の最後は起点の時刻
    torch.testing.assert_close(x[0, :, 0], year_data.x[o - INPUT_LENGTH + 1])
    torch.testing.assert_close(y[0, :, 0], year_data.y[o + 1])  # 正解は次の時刻から
    torch.testing.assert_close(y[0, :, -1], year_data.y[o + OUTPUT_LENGTH])
    assert torch.equal(m[0, :, 0], year_data.observed[o + 1])


def test_normalize_adjacency_rows():
    kernel = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    adj = normalize_adjacency(kernel)
    np.testing.assert_allclose(adj.sum(1), [1.0, 1.0, 0.0], atol=1e-5)  # 近くに何もない行は 0
    assert adj.dtype == np.float32
