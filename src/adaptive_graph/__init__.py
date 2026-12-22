"""Traffic forecasting that follows a changing road network without retraining.

A predictor trained once in the first year stays frozen. Only the node
embeddings ``E`` (d = 8, which define the graph ``softmax(ReLU(E Eᵀ))``) and
a small shared MLP are updated online, at every step without pauses.

Run the method with ``python -m adaptive_graph``. Each run writes its summary
to ``metrics.json`` in the output directory. The modules ``data``,
``metrics``, ``train``, ``records``, and ``memory`` are shared with the
baselines.
"""
