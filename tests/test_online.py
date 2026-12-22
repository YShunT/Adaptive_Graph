"""online.py：直近1週間のバッファと、休止なしの1年分の逐次更新。"""

from __future__ import annotations

import numpy as np
import torch

from adaptive_graph.data import split_origins
from adaptive_graph.metrics import YearRecorder
from adaptive_graph.online import RecentBuffer, run_online_year
from adaptive_graph.run import build_model


def test_recent_buffer_keeps_the_latest_windows():
    buffer = RecentBuffer(5, np.random.default_rng(0))
    for o in range(100):
        buffer.add(o)
    assert buffer.items == [95, 96, 97, 98, 99]
    assert set(buffer.sample(8)) == {95, 96, 97, 98, 99}
    sample = buffer.sample(3)
    assert len(set(sample)) == 3


def run_year(year_data, online_cfg):
    model = build_model(0, year_data.num_nodes)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    recorder = YearRecorder(year_data, year_data.sensor_ids)
    stats = run_online_year(model, year_data, recorder, np.random.default_rng(1), online_cfg)
    return model, before, recorder, stats


def test_only_E_and_the_mlp_move(year_data, online_cfg):  # noqa: N802
    model, before, _, _ = run_year(year_data, online_cfg)
    after = model.state_dict()
    moved = {k.split(".")[0] for k in before if not torch.equal(before[k], after[k])}
    assert moved == {"graph", "mlp"}  # E と MLP。予測器は動かない


def test_updates_at_every_step(year_data, online_cfg):
    """休止なし：最初の正解がそろった後は、毎ステップ1回ずつ更新する。"""
    _, _, _, stats = run_year(year_data, online_cfg)
    assert stats["updates"] == stats["steps"] - 12  # 最初の12ステップは、正解がまだそろわない


def test_every_evaluated_origin_is_predicted(year_data, online_cfg):
    _, _, recorder, _ = run_year(year_data, online_cfg)
    metrics = recorder.result()["metrics"]["all"]
    for split in ("train", "val", "test"):
        m = year_data.observed[split_origins(year_data, split)[:, None] + np.arange(1, 13)]
        assert metrics[split]["12"]["observed_count"] == int(m.sum())
