"""Run the proposed method, one seed after another.

For each seed:

* Pretraining (first year): train the predictor on the distance graph, then
  freeze it and train ``E`` (d = 8) and the shared MLP.
* Online (second year on): predict every split of each year in time order
  while updating ``E`` and the shared MLP at every step, sampling from the
  last week. The predictor is never retrained.

Usage (from the repository root):

  uv run python -m adaptive_graph experiments/proposed_smoke --smoke
  uv run python -m adaptive_graph experiments/proposed --device cuda:0

An interrupted run resumes from the same output directory, skipping finished
seeds and finished pretraining.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_year, read_scaler
from .memory import DEFAULT_LIMIT_GB, peak, release, setup
from .metrics import YearRecorder
from .model import AdaptiveGraphModel, EmbeddingBank, EmbeddingGraph, Predictor, SharedMLP
from .online import run_online_year
from .records import (
    DEFAULT_CACHE_DIR,
    DEFAULT_SEEDS,
    Logger,
    check_config,
    write_json,
    write_metrics,
)
from .train import Log, fit

EMBED_DIM = 8
BOTTLENECK = 4
INIT_TOP_K = 5  # number of nearest known sensors used to build a new sensor's row of E
BUFFER_SIZE = 2016  # one week of 5-minute windows
SMOKE_BUFFER_SIZE = 200


def make_config(args: argparse.Namespace) -> dict:
    """Return the settings that affect results.

    They are saved in the output directory and checked when a run resumes.
    """
    return {
        "cache_dir": str(args.cache_dir),
        "years": list(range(args.first_year, args.last_year + 1)),
        "limit_slots": args.limit_slots,
        "lam": 1.0,  # the graph is S alone
        "embed_dim": EMBED_DIM,
        "bottleneck": BOTTLENECK,
        "init_top_k": INIT_TOP_K,
        # pretraining of the predictor
        "predictor": {
            "optimizer": "adamw",
            "lr": 0.03,
            "batch_size": 128,
            "epochs": args.epochs,
            "patience": 5,
            "loss": "mse",
        },
        # pretraining of E and the shared MLP
        "module_warmup": {
            "optimizer": "adam",
            "lr": 1e-3,
            "batch_size": 128,
            "epochs": args.epochs,
            "patience": 5,
            "loss": "mae",
        },
        # online updates of E and the shared MLP
        "online": {
            "lr": 1e-3,
            "loss": "mae",
            "replay_size": 8,
            "buffer_size": SMOKE_BUFFER_SIZE if args.smoke else BUFFER_SIZE,
        },
    }


def build_model(seed: int, num_nodes: int) -> AdaptiveGraphModel:
    """Build the model at initialization.

    Args:
        seed: Random seed.
        num_nodes: Number of sensors in the first year.

    Returns:
        The model.
    """
    torch.manual_seed(seed)
    predictor = Predictor()
    torch.manual_seed(seed + 1)
    # An earlier version drew random numbers for an unused part here. Skip the same
    # amount to keep the shared MLP's initial values (and the results) unchanged.
    torch.randn(8, 12, BOTTLENECK)
    mlp = SharedMLP(bottleneck=BOTTLENECK)
    generator = torch.Generator().manual_seed(seed + 1)
    embedding = torch.randn(num_nodes, EMBED_DIM, generator=generator)
    return AdaptiveGraphModel(predictor, mlp, EmbeddingGraph(embedding))


def load_checkpoint(model: AdaptiveGraphModel, state: dict, path: Path) -> None:
    """Load the model weights of a checkpoint.

    Checkpoints of the ablation code also store ``graph.rho`` (λ as a logit);
    they are accepted only if λ is 1.

    Raises:
        SystemExit: If the checkpoint's λ is not 1.
    """
    weights = dict(state["model"])
    rho = weights.pop("graph.rho", None)
    if rho is not None and not np.isclose(float(torch.sigmoid(rho)), 1.0):
        raise SystemExit(f"{path} の λ（{float(torch.sigmoid(rho))}）が 1 ではない")
    model.load_state_dict(weights)


def pretrain(
    seed: int, cfg: dict, data, path: Path, device: torch.device, log: Log
) -> tuple[AdaptiveGraphModel, EmbeddingBank, dict]:
    """Pretrain in the first year, or load the saved pretraining.

    Args:
        seed: Random seed.
        cfg: Config from :func:`make_config`.
        data: First year.
        path: Checkpoint file.
        device: Device of the run.
        log: Progress logger.

    Returns:
        ``(model, embedding bank, record)``.
    """
    model = build_model(seed, data.num_nodes).to(device)
    if path.exists():
        state = torch.load(path, map_location=device)
        load_checkpoint(model, state, path)
        log(f"seed {seed}: 事前学習を読み込んだ")
        return model, EmbeddingBank(state["bank"]), state["info"]

    log(f"seed {seed}: {data.year}年（{data.num_nodes}地点）で予測器を事前学習")
    params = model.train_only(model.predictor.parameters())
    rng = np.random.default_rng(seed)
    tag = f"s{seed} 予測器"
    predictor_info = fit(model.predictor, params, data, rng, cfg["predictor"], log, tag)
    release(device)

    log(f"seed {seed}: 予測器を凍結して、E・MLP を事前学習")
    params = model.train_only(model.adaptive_parameters())
    rng = np.random.default_rng(seed + 1)
    tag = f"s{seed} E・MLP"
    module_info = fit(model, params, data, rng, cfg["module_warmup"], log, tag)
    release(device)

    bank = EmbeddingBank()
    bank.store(data.sensor_ids, model.graph.E)
    info = {"predictor": predictor_info, "module": module_info, "lambda": 1.0}
    state = {"model": model.state_dict(), "bank": bank.rows, "info": info}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)
    log(f"seed {seed}: 事前学習が完了")
    return model, bank, info


def run_seed(seed: int, cfg: dict, out: Path, device: torch.device, log: Log) -> None:
    """Run one seed and write ``results/seed<k>.json``. Skip finished seeds."""
    result_path = out / "results" / f"seed{seed}.json"
    if result_path.exists():
        log(f"seed {seed}: 結果があるので飛ばす")
        return
    cache = Path(cfg["cache_dir"])
    first, *online_years = cfg["years"]
    scaler = read_scaler(cache, first)  # the first year's statistics for all years
    data = load_year(cache, first, scaler, device, cfg["limit_slots"])
    checkpoint = out / "checkpoints" / f"seed{seed}.pt"
    model, bank, info = pretrain(seed, cfg, data, checkpoint, device, log)

    rows, start = [], time.time()
    for year in online_years:
        tic = time.time()
        previous_ids = data.sensor_ids
        del data  # free the previous year before loading the next
        data = load_year(cache, year, scaler, device, cfg["limit_slots"])
        embedding, initialized = bank.build(data.sensor_ids, data.kernel, cfg["init_top_k"])
        model.graph.set_embedding(embedding.to(device))
        recorder = YearRecorder(data, previous_ids)
        row = {
            "year": year,
            "sensors": data.num_nodes,
            "E_initialized_rows": initialized,
            "new_to_previous": len(recorder.cohorts.get("new_to_previous", ())),
        }
        rng = np.random.default_rng([seed, year])
        row["online"] = run_online_year(model, data, recorder, rng, cfg["online"])
        bank.store(data.sensor_ids, model.graph.E)
        row.update(recorder.result())
        row["seconds"] = time.time() - tic
        rows.append(row)
        release(device)
        m = row["metrics"]["all"]
        log(
            f"seed {seed} {year}（{data.num_nodes}地点）: "
            f"MAE 全期間={m['all_splits']['12']['MAE']:.3f} テスト={m['test']['12']['MAE']:.3f}  "
            f"逐次更新 {row['online']['updates']}回  {row['seconds']:.0f}秒"
        )

    result: dict = {
        "seed": seed,
        "years": rows,
        "seconds": time.time() - start,
        "pretrain": info,
        "params": {
            "predictor": sum(p.numel() for p in model.predictor.parameters()),
            "mlp": sum(p.numel() for p in model.mlp.parameters()),
            "E_last_year": model.graph.E.numel(),
        },
    }
    write_json(result_path, result)
    log(f"seed {seed}: 完了（オンライン {result['seconds'] / 60:.1f}分）")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command-line arguments."""
    ap = argparse.ArgumentParser(
        prog="python -m adaptive_graph",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("out", type=Path, help="output directory, e.g. experiments/proposed")
    ap.add_argument(
        "--seeds", type=int, nargs="+", help="default: 42 to 46 (only 42 with --smoke)"
    )
    ap.add_argument("--device", default="cpu", help="cpu, cuda:0, ...")
    ap.add_argument(
        "--gpu-mem-gb", type=float, default=DEFAULT_LIMIT_GB, help="GPU memory cap in GB"
    )
    ap.add_argument(
        "--allow-shared-gpu",
        action="store_true",
        help="start on a GPU used by others if enough memory is free (only with permission)",
    )
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--first-year", type=int, default=2001, help="year of pretraining")
    ap.add_argument("--last-year", type=int, default=2025)
    ap.add_argument("--epochs", type=int, default=100, help="maximum epochs of pretraining")
    ap.add_argument(
        "--limit-slots", type=int, help="quick check: use only the first slots of each year"
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="quick check: 2008-2009, 1,500 slots per year, 2 epochs, a buffer of 200 windows",
    )
    args = ap.parse_args(argv)
    args.cache_dir = args.cache_dir.resolve()
    if args.smoke:
        args.first_year, args.last_year, args.limit_slots, args.epochs = 2008, 2009, 1500, 2
    if args.seeds is None:
        args.seeds = [42] if args.smoke else list(DEFAULT_SEEDS)
    return args


def main(argv: list[str] | None = None) -> None:
    """Run every seed with the given arguments."""
    args = parse_args(argv)
    device = torch.device(args.device)
    setup(device, args.gpu_mem_gb, args.allow_shared_gpu)

    out = args.out
    for sub in ("results", "checkpoints"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cfg = make_config(args)
    check_config(out / "config.json", cfg)

    log = Logger(out / "run.log")
    log(
        f"開始：seeds={args.seeds} device={device} "
        f"years={cfg['years'][0]}〜{cfg['years'][-1]} d={cfg['embed_dim']} λ={cfg['lam']}"
    )
    for seed in args.seeds:
        run_seed(seed, cfg, out, device, log)
        mae = write_metrics(out)["mean"]["test"]["all"]["MAE"]
        log(f"metrics.json を更新：test MAE（シードの平均）= {mae:.3f}")
    log(peak(device))
    log(f"すべて完了：{out / 'metrics.json'}")


if __name__ == "__main__":
    main()
