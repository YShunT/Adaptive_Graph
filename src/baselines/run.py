"""Run the baselines one method and one seed after another; results go to <out>/<method>/.

Each baseline is one module of this package (online_an.py, retrain.py,
st_ttc.py, trafficstream.py, eac.py, online_nn.py, pretrain.py); this module
holds the flow of a year that they share.

Every method is evaluated the same way: pretrain in the first year; then, in
each year, predict the train and val splits with the model from the previous
years, train the method at the end of the val split, and predict the test
split. Inputs are normalized with the train statistics of the year the model
was last trained on: the previous year's before retraining, the current
year's after it, and unchanged in a year without training. Data, metrics, the
predictor, and the training loop are shared with adaptive_graph.

Usage (from the repository root):

  uv run python -m baselines experiments/baselines_smoke --smoke
  uv run python -m baselines experiments/baselines --device cuda:0
  uv run python -m baselines experiments/baselines --methods online_an retrain --device cuda:0

An interrupted run resumes from the same output directory, skipping finished
(method, seed) pairs.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from adaptive_graph.data import Scaler, YearData, load_year, read_scaler, split_origins
from adaptive_graph.memory import DEFAULT_LIMIT_GB, peak, release, setup
from adaptive_graph.metrics import YearRecorder
from adaptive_graph.records import (
    DEFAULT_CACHE_DIR,
    DEFAULT_SEEDS,
    Logger,
    check_config,
    write_json,
    write_metrics,
)
from adaptive_graph.train import Log, fit

from .common import TRAINING, Method, Previous
from .eac import EAC
from .online_an import OnlineAN
from .online_nn import OnlineNN
from .pretrain import Pretrain
from .retrain import Retrain
from .st_ttc import STTTC
from .trafficstream import TrafficStream

METHODS: dict[str, Method] = {
    m.name: m
    for m in (OnlineAN(), Retrain(), STTTC(), TrafficStream(), EAC(), OnlineNN(), Pretrain())
}
METHODS_HELP = "methods to run (default: all).\n" + "\n".join(
    f"{name}: {m.help}" for name, m in METHODS.items()
)


def make_config(method: str, args: argparse.Namespace) -> dict:
    """Return the settings that affect results.

    They are saved in the output directory and checked when a run resumes.
    """
    cfg = {"pretrain": TRAINING, **METHODS[method].config}
    for key in ("pretrain", "yearly"):
        if cfg[key]:
            cfg[key] = {**cfg[key], "epochs": args.epochs}
    return {
        "method": method,
        "cache_dir": str(args.cache_dir),
        "years": list(range(args.first_year, args.last_year + 1)),
        "limit_slots": args.limit_slots,
        "scaler": "その時点のモデルを最後に学習した年の train 区間",
        **cfg,
    }


def model_scaler(cache_dir: Path, trained_year: int, year: int) -> Scaler | None:
    """Return the scaler for ``year``: the train statistics of ``trained_year``.

    Returns ``None`` (the cached data, normalized with the year's own
    statistics) when ``trained_year`` is ``year`` itself.
    """
    return None if trained_year == year else read_scaler(cache_dir, trained_year)


def learn_year(
    method: str,
    model: torch.nn.Module,
    previous: Previous,
    data: YearData,
    rng: np.random.Generator,
    cfg: dict,
    log: Log,
    tag: str,
) -> tuple[torch.nn.Module, dict | None]:
    """Train the method at the end of the val split (nothing if ``cfg["yearly"]`` is ``None``).

    Returns:
        ``(trained model, record)``. The record is ``None`` if nothing was trained.
    """
    if cfg["yearly"] is None:
        return model, None
    return METHODS[method].learn(model, previous, data, rng, cfg, log, tag)


def evaluate(
    method: str,
    model: torch.nn.Module,
    data: YearData,
    recorder: YearRecorder,
    splits: tuple[str, ...],
    cfg: dict,
    row: dict,
) -> None:
    """Predict the origins of ``splits`` and add them to ``recorder``.

    Methods with a calibrator (ST-TTC) predict in time order while calibrating.
    """
    origins = np.concatenate([split_origins(data, s) for s in splits])
    updates = METHODS[method].evaluate(model, data, recorder, origins, cfg)
    if updates is not None:
        row["updates"] = row.get("updates", 0) + updates


def run_seed(method: str, seed: int, cfg: dict, out: Path, device: torch.device, log: Log) -> None:
    """Run one method and seed and write ``results/seed<k>.json``. Skip finished runs."""
    result_path = out / "results" / f"seed{seed}.json"
    name = f"{method} seed {seed}"
    if result_path.exists():
        log(f"{name}: 結果があるので飛ばす")
        return
    cache = Path(cfg["cache_dir"])
    limit = cfg["limit_slots"]
    first, *online_years = cfg["years"]
    data = load_year(cache, first, None, device, limit)

    torch.manual_seed(seed)
    model = METHODS[method].build(data.sensor_ids, cfg).to(device)
    rng = np.random.default_rng(seed)  # one generator for shuffling, kept across years
    log(f"{name}: {first}年（{data.num_nodes}地点）で事前学習")
    tag = f"{name} 事前学習"
    pretrain_info = fit(model, model.parameters(), data, rng, cfg["pretrain"], log, tag)
    release(device)
    trained_year = first  # year the model was last trained on (its statistics normalize inputs)

    rows, start = [], time.time()
    for year in online_years:
        tic = time.time()
        # only TrafficStream, which compares distributions, keeps the previous year on the device
        previous: Previous
        if METHODS[method].keeps_previous_year:
            previous = data
        else:
            previous = SimpleNamespace(sensor_ids=data.sensor_ids)
        del data  # free the previous year before loading the next
        data = load_year(cache, year, model_scaler(cache, trained_year, year), device, limit)
        recorder = YearRecorder(data, previous.sensor_ids)
        row: dict = {
            "year": year,
            "sensors": data.num_nodes,
            "new_to_previous": len(recorder.cohorts.get("new_to_previous", ())),
            "scaler_years": {"train_val": trained_year},
        }
        METHODS[method].start_year(model, data)

        evaluate(method, model, data, recorder, ("train", "val"), cfg, row)
        if cfg["yearly"] is not None:  # switch to the year's own statistics for training
            del data
            release(device)
            data = load_year(cache, year, None, device, limit)
        model, row["yearly"] = learn_year(method, model, previous, data, rng, cfg, log, name)
        release(device)
        if row["yearly"] is not None:
            trained_year = year
        elif cfg["yearly"] is not None:  # training skipped: keep the previous statistics
            del data
            release(device)
            data = load_year(cache, year, model_scaler(cache, trained_year, year), device, limit)
        row["scaler_years"]["test"] = trained_year
        evaluate(method, model, data, recorder, ("test",), cfg, row)
        row.update(recorder.result())
        row["seconds"] = time.time() - tic
        rows.append(row)
        release(device)
        m = row["metrics"]["all"]
        log(
            f"{name} {year}（{data.num_nodes}地点）: "
            f"MAE 全期間={m['all_splits']['12']['MAE']:.3f} テスト={m['test']['12']['MAE']:.3f}  "
            f"{row['seconds']:.0f}秒"
        )

    result: dict = {
        "method": method,
        "seed": seed,
        "years": rows,
        "seconds": time.time() - start,
        "pretrain": pretrain_info,
        "params": {"total_last_year": sum(p.numel() for p in model.parameters())},
    }
    write_json(result_path, result)
    log(f"{name}: 完了（{result['seconds'] / 60:.1f}分）")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command-line arguments."""
    ap = argparse.ArgumentParser(
        prog="python -m baselines",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("out", type=Path, help="output directory, with one subdirectory per method")
    ap.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=list(METHODS), help=METHODS_HELP
    )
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
    ap.add_argument("--epochs", type=int, default=100, help="maximum epochs of each training")
    ap.add_argument(
        "--limit-slots", type=int, help="quick check: use only the first slots of each year"
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="quick check: 2008-2009, 1,500 slots per year, 2 epochs",
    )
    args = ap.parse_args(argv)
    args.cache_dir = args.cache_dir.resolve()
    if args.smoke:
        args.first_year, args.last_year, args.limit_slots, args.epochs = 2008, 2009, 1500, 2
    if args.seeds is None:
        args.seeds = [42] if args.smoke else list(DEFAULT_SEEDS)
    return args


def main(argv: list[str] | None = None) -> None:
    """Run every method and seed with the given arguments."""
    args = parse_args(argv)
    device = torch.device(args.device)
    setup(device, args.gpu_mem_gb, args.allow_shared_gpu)

    configs = {method: make_config(method, args) for method in args.methods}
    for method, cfg in configs.items():  # check every config before any run starts
        (args.out / method / "results").mkdir(parents=True, exist_ok=True)
        check_config(args.out / method / "config.json", cfg)

    log = Logger(args.out / "run.log")
    log(
        f"開始：methods={args.methods} seeds={args.seeds} device={device} "
        f"years={args.first_year}〜{args.last_year}"
    )
    for method, cfg in configs.items():
        for seed in args.seeds:
            run_seed(method, seed, cfg, args.out / method, device, log)
            mae = write_metrics(args.out / method)["mean"]["test"]["all"]["MAE"]
            log(f"{method}: metrics.json を更新：test MAE（シードの平均）= {mae:.3f}")
    log(peak(device))
    log(f"すべて完了：{args.out}/<手法>/metrics.json")


if __name__ == "__main__":
    main()
