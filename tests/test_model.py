"""model.py：予測器・共通MLP・E のグラフ・E の表と、モデルの組み立て（提案手法の最終形）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from adaptive_graph.model import EmbeddingBank, EmbeddingGraph, Predictor, SharedMLP
from adaptive_graph.run import build_model, load_checkpoint


def test_predictor_shape_and_size():
    predictor = Predictor()
    x, adj = torch.randn(2, 5, 12), torch.eye(5)
    assert predictor(x, adj).shape == (2, 5, 12)
    assert sum(p.numel() for p in predictor.parameters()) == 3308


def test_shared_mlp_starts_as_identity():
    mlp = SharedMLP()
    x = torch.randn(3, 4, 12)
    torch.testing.assert_close(mlp(x), x)
    assert sum(p.numel() for p in mlp.parameters()) == 112


def test_embedding_graph_is_row_softmax():
    emb = torch.randn(5, 8)
    graph = EmbeddingGraph(emb)()
    torch.testing.assert_close(graph.sum(1), torch.ones(5))  # softmax なので各行の和は 1
    torch.testing.assert_close(graph, torch.softmax(torch.relu(emb @ emb.T), dim=1))
    assert len(list(EmbeddingGraph(emb).parameters())) == 1  # 学習するのは E だけ


def test_model_ignores_the_distance_graph():
    model = build_model(0, 5)
    x = torch.randn(2, 5, 12)
    assert torch.equal(model(x, torch.eye(5)), model(x, torch.rand(5, 5)))


def test_model_sizes():
    model = build_model(42, 7)
    assert model.graph.E.shape == (7, 8)
    assert sum(p.numel() for p in model.mlp.parameters()) == 112


def test_adaptive_parameters_are_E_and_the_mlp():  # noqa: N802
    model = build_model(42, 5)
    want = [model.graph.E, *model.mlp.parameters()]
    assert [id(p) for p in model.adaptive_parameters()] == [id(p) for p in want]
    model.graph.set_embedding(torch.zeros(3, 8))  # 年が変わって E を差し替えても追う
    assert model.adaptive_parameters()[0] is model.graph.E


def test_initial_weights_depend_only_on_the_seed():
    a, b, c = build_model(42, 7), build_model(42, 7), build_model(43, 7)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not torch.equal(sa["graph.E"], sc["graph.E"])


def test_train_only_freezes_everything_else():
    model = build_model(0, 4)
    params = model.train_only(model.mlp.parameters())
    assert all(p.requires_grad for p in params)
    assert not model.graph.E.requires_grad
    assert not any(p.requires_grad for p in model.predictor.parameters())


def test_checkpoint_of_the_ablation_code_loads_only_with_lambda_one():
    model = build_model(0, 4)
    weights = model.state_dict()
    load_checkpoint(model, {"model": {**weights, "graph.rho": torch.tensor(float("inf"))}}, Path())
    with pytest.raises(SystemExit):
        load_checkpoint(model, {"model": {**weights, "graph.rho": torch.tensor(0.0)}}, Path())


def test_embedding_bank_reuses_and_initializes_rows():
    bank = EmbeddingBank()
    bank.store(np.array([1, 2, 3]), torch.tensor([[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]))
    ids = np.array([2, 7, 8, 1])  # 7・8 は新しいセンサ
    kernel = np.zeros((4, 4), dtype=np.float32)
    kernel[1, 0], kernel[1, 3] = 3.0, 1.0  # 7 の近くに 2 と 1
    emb, initialized = bank.build(ids, kernel, top_k=5)
    assert initialized == 2
    torch.testing.assert_close(emb[0], torch.tensor([0.0, 1.0]))  # 戻ってきた行はそのまま
    torch.testing.assert_close(emb[3], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(emb[1], torch.tensor([0.25, 0.75]))  # 重み 1:3 の平均
    torch.testing.assert_close(emb[2], torch.tensor([0.5, 0.5]))  # 近くにない：今年の既知の平均


def test_embedding_bank_needs_a_known_row():
    with pytest.raises(ValueError):
        EmbeddingBank({1: np.zeros(2)}).build(np.array([5]), np.zeros((1, 1)), top_k=5)
