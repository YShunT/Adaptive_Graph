"""Run records: progress logs, config checks, result files, and ``metrics.json``."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .metrics import GROUPS, METRIC_NAMES, PERIODS, run_summary

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = ROOT / "datasets/pems03_2001_2025/caches/pems03"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


class Logger:
    """Write timestamped lines to both stdout and a file.

    Args:
        path: Log file. Lines are appended.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, msg: str) -> None:
        """Write one line."""
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def check_config(path: Path, cfg: dict) -> None:
    """Write ``cfg`` to ``path``, or stop if ``path`` already holds a different config.

    Raises:
        SystemExit: If the existing config differs. Use another output directory.
    """
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != cfg:
        raise SystemExit(f"{path} の設定と今回の設定が違う。別の出力先を使うこと。")
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")


def write_json(path: Path, obj: dict) -> None:
    """Write JSON atomically, so an interrupted run never leaves a broken file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.rename(path)


METRICS_DEFINITION = (
    "MAE, RMSE, and MAPE over horizons 1 to 12. Splits are pooled by observation count, "
    "years are averaged with equal weight, and mean and std (ddof=1) are taken over seeds. "
    "existing: sensors present in the previous year; new: sensors absent in it."
)


def write_metrics(out: Path) -> dict:
    """Summarize every finished seed of a run into ``out/metrics.json``.

    The file is rebuilt from ``out/results/seed*.json`` each time, so it always
    lists exactly the finished seeds.

    Args:
        out: Output directory of one run (one method).

    Returns:
        The written content: ``definition``, ``seeds``, ``mean``, and ``std``,
        each summary indexed as ``[period][group][metric]``.
    """
    seeds = {}
    for path in sorted((out / "results").glob("seed*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        seeds[str(result["seed"])] = run_summary(result["years"])
    mean: dict = {}
    std: dict = {}
    for period in PERIODS:
        mean[period], std[period] = {}, {}
        for group in GROUPS:
            mean[period][group], std[period][group] = {}, {}
            for name in METRIC_NAMES:
                values = [
                    s[period][group][name]
                    for s in seeds.values()
                    if s[period][group][name] is not None
                ]
                mean[period][group][name] = float(np.mean(values)) if values else None
                std[period][group][name] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                )
    metrics = {"definition": METRICS_DEFINITION, "seeds": seeds, "mean": mean, "std": std}
    write_json(out / "metrics.json", metrics)
    return metrics
