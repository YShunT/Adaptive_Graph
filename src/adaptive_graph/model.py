"""Model of the proposed method (the final configuration: d = 8, λ = 1).

::

    X ──▶ shared MLP ──▶ X̃ ──▶ predictor (GCN → 1D conv → GCN → linear) ──▶ Ŷ
    E ──▶ S = softmax(ReLU(E Eᵀ)) ────────────────▶ both GCNs of the predictor

Roles of the parts:

* Predictor: trained in the first year on the distance graph, then frozen and
  never retrained. The baselines use the same predictor.
* Shared MLP and ``E``: pretrained in the first year with the predictor
  frozen, then updated online at every step.
* The graph is built from ``E`` alone (λ = 1); the distance graph is used only
  to pretrain the predictor and to place new sensors' rows of ``E``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class GCNConv(nn.Module):
    """Graph convolution: a linear map of the neighbor sum ``adj @ x`` plus a linear map of ``x``.

    Args:
        in_features: Input feature size.
        out_features: Output feature size.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight_neigh = nn.Linear(in_features, out_features, bias=True)
        self.weight_self = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Apply the convolution to ``x`` of shape ``[B, N, C]``."""
        # Same values as torch.matmul(adj, x), in a single matrix product (faster on the CPU)
        b, n, c = x.shape
        mixed = (adj @ x.transpose(0, 1).reshape(n, b * c)).reshape(n, b, c).transpose(0, 1)
        return self.weight_neigh(mixed) + self.weight_self(x)


class Predictor(nn.Module):
    """Predictor computing the same as EvoXXLTraffic's ``TrafficStream_Model`` (3,308 parameters).

    Online-AN and the other baselines use the same predictor.

    Args:
        length: Input and output length.
        hidden: Hidden size of the first GCN.
        dropout: Dropout on the output, applied only in training (as in the original code).
    """

    def __init__(self, length: int = 12, hidden: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = dropout
        self.gcn1 = GCNConv(length, hidden)
        self.gcn2 = GCNConv(hidden, length)
        self.tcn1 = nn.Conv1d(1, 1, kernel_size=3, padding=1)
        self.fc = nn.Linear(length, length)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Predict ``[B, N, 12]`` in original units (vehicles per 5 min)."""
        y = self.fc(F.gelu(self.feature(x, adj)))
        if self.dropout > 0 and self.training:
            y = F.dropout(y, p=self.dropout, training=True)
        return y

    def feature(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Return the features ``[B, N, 12]`` before the final linear layer."""
        h = F.relu(self.gcn1(x, adj))  # [B, N, 64]
        h = self.feature_conv(h)
        return self.gcn2(h, adj) + x  # residual connection to the input

    def feature_conv(self, h: torch.Tensor) -> torch.Tensor:
        """Apply ``tcn1`` along the feature axis.

        ``Conv1d`` is very slow on the CPU, so the convolution is computed as a
        weighted sum of shifted copies.
        """
        w = self.tcn1.weight.view(3)
        hp = F.pad(h, (1, 1))
        return w[0] * hp[..., :-2] + w[1] * hp[..., 1:-1] + w[2] * hp[..., 2:] + self.tcn1.bias


class SharedMLP(nn.Module):
    """Shared MLP ``X̃ = X + ReLU(X W1 + b1) W2 + b2`` with weights shared by all nodes (12→4→12).

    ``W2`` and ``b2`` start at zero, so the MLP is the identity before training.

    Args:
        length: Input and output length.
        bottleneck: Hidden size.
    """

    def __init__(self, length: int = 12, bottleneck: int = 4) -> None:
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(length, bottleneck) / np.sqrt(length))
        self.b1 = nn.Parameter(torch.zeros(bottleneck))
        self.W2 = nn.Parameter(torch.zeros(bottleneck, length))
        self.b2 = nn.Parameter(torch.zeros(length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform the input ``[B, N, 12]``."""
        return x + F.relu(x @ self.W1 + self.b1) @ self.W2 + self.b2


class EmbeddingGraph(nn.Module):
    """Graph ``S = softmax(ReLU(E Eᵀ))`` from the node embeddings, normalized row-wise.

    Args:
        embedding: Node embeddings ``E`` of shape ``[N, d]``.
    """

    def __init__(self, embedding: torch.Tensor) -> None:
        super().__init__()
        self.set_embedding(embedding)

    def set_embedding(self, embedding: torch.Tensor) -> None:
        """Replace ``E`` with one ordered like the current year's sensors, shape ``[N, d]``."""
        self.E = nn.Parameter(embedding.clone())

    def forward(self) -> torch.Tensor:
        """Return the graph ``[N, N]``."""
        return torch.softmax(F.relu(self.E @ self.E.T), dim=1)


class AdaptiveGraphModel(nn.Module):
    """Predictor, shared MLP, and the graph from ``E``.

    Args:
        predictor: Predictor.
        mlp: Shared MLP.
        graph: Graph from the node embeddings.
    """

    def __init__(self, predictor: Predictor, mlp: SharedMLP, graph: EmbeddingGraph) -> None:
        super().__init__()
        self.predictor = predictor
        self.mlp = mlp
        self.graph = graph

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Predict ``[B, N, 12]`` from the input ``[B, N, 12]``.

        ``adj`` (the distance graph) is not used. It is accepted so that the
        model is called like the predictor in training and prediction.
        """
        return self.predictor(self.mlp(x), self.graph())

    def adaptive_parameters(self) -> list[nn.Parameter]:
        """Return ``E`` and the shared MLP: the parameters pretrained second and updated online.

        ``E`` is replaced every year, so the parameters are looked up on each call.
        """
        return [self.graph.E, *self.mlp.parameters()]

    def train_only(self, params: Iterable[nn.Parameter]) -> list[nn.Parameter]:
        """Make ``params`` trainable and freeze every other parameter."""
        params = list(params)
        self.requires_grad_(False)
        for p in params:
            p.requires_grad_(True)
        return params


class EmbeddingBank:
    """Map from station ID to its row of ``E``.

    Rows of sensors that disappear are kept and reused when they come back.

    Args:
        rows: Initial rows.
    """

    def __init__(self, rows: dict[int, np.ndarray] | None = None) -> None:
        self.rows = dict(rows or {})

    def store(self, ids: np.ndarray, embedding: torch.Tensor) -> None:
        """Save the rows of ``embedding`` under the station IDs ``ids``."""
        for s, row in zip(ids, embedding.detach().cpu().numpy(), strict=True):
            self.rows[int(s)] = row.copy()

    def build(self, ids: np.ndarray, kernel: np.ndarray, top_k: int) -> tuple[torch.Tensor, int]:
        """Build ``E`` ordered like ``ids``.

        A new sensor's row is the kernel-weighted mean of the rows of its
        ``top_k`` nearest known sensors, or the mean of all known rows if no
        known sensor is nearby (all weights are zero).

        Args:
            ids: Station IDs of the current year.
            kernel: Distance kernel ``[N, N]`` ordered like ``ids``.
            top_k: Number of nearest known sensors to average.

        Returns:
            ``(E, number of newly built rows)``.

        Raises:
            ValueError: If no sensor in ``ids`` has a stored row.
        """
        known = np.array([int(s) in self.rows for s in ids])
        if not known.any():
            raise ValueError("E の行を持つセンサが1つもない")
        dim = len(next(iter(self.rows.values())))
        emb = np.zeros((len(ids), dim), dtype=np.float32)
        for i in np.flatnonzero(known):
            emb[i] = self.rows[int(ids[i])]
        candidates = np.flatnonzero(known)
        for i in np.flatnonzero(~known):
            w = kernel[i, candidates].astype(np.float64)
            nearest = np.argsort(-w)[:top_k]
            w = w[nearest]
            if w.sum() > 0:
                emb[i] = (w[:, None] * emb[candidates[nearest]]).sum(0) / w.sum()
            else:
                emb[i] = emb[candidates].mean(0)
        return torch.from_numpy(emb), int((~known).sum())
