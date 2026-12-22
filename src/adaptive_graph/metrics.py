"""Masked MAE, RMSE, and MAPE, and their aggregation over one year.

The metric definitions match ``metrics.py`` of EvoXXLTraffic benchmark_v2.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .data import SPLITS, YearData, split_origins

HORIZONS = (3, 6, 12)
MAPE_EPSILON = 1e-6
SLOTS_PER_DAY = 288


class MetricAccumulator:
    """Running sums for MAE, RMSE, and MAPE.

    MAE and RMSE use every observed target, zeros included. MAPE uses only
    targets with ``|y| > 1e-6``.
    """

    def __init__(self) -> None:
        self.n = self.mape_n = 0
        self.abs_sum = self.sq_sum = self.ape_sum = 0.0

    def update(self, prediction: np.ndarray, target: np.ndarray, observed: np.ndarray) -> None:
        """Add the errors at the observed positions.

        Raises:
            ValueError: If a prediction at an observed position is not finite.
        """
        y = target[observed].astype(np.float64)
        p = prediction[observed].astype(np.float64)
        if not np.isfinite(p).all():
            raise ValueError("観測のある所に有限でない予測がある")
        err = np.abs(y - p)
        self.n += len(y)
        self.abs_sum += float(err.sum())
        self.sq_sum += float(np.square(err).sum())
        eligible = np.abs(y) > MAPE_EPSILON
        self.mape_n += int(eligible.sum())
        self.ape_sum += float((err[eligible] / np.abs(y[eligible])).sum())

    def merge(self, other: MetricAccumulator) -> None:
        """Add the sums of another accumulator."""
        self.n += other.n
        self.mape_n += other.mape_n
        self.abs_sum += other.abs_sum
        self.sq_sum += other.sq_sum
        self.ape_sum += other.ape_sum

    def result(self) -> dict:
        """Return the metrics and counts. A metric without samples is ``None``."""
        return {
            "MAE": self.abs_sum / self.n if self.n else None,
            "RMSE": (self.sq_sum / self.n) ** 0.5 if self.n else None,
            "MAPE": 100 * self.ape_sum / self.mape_n if self.mape_n else None,
            "observed_count": self.n,
            "mape_count": self.mape_n,
        }


class YearRecorder:
    """Aggregate one year of predictions by split, cohort, and horizon, plus a daily MAE.

    The value for horizon ``h`` pools steps 1 to ``h``. The cohorts are
    ``all`` (every sensor) and ``new_to_previous`` (sensors absent in the
    previous year, including ones that disappeared and came back).

    Args:
        data: Year being recorded.
        previous_ids: Station IDs of the previous year.
    """

    def __init__(self, data: YearData, previous_ids: np.ndarray) -> None:
        new = np.flatnonzero(~np.isin(data.sensor_ids, previous_ids))
        self.cohorts = {"all": np.arange(data.num_nodes)}
        if len(new):
            self.cohorts["new_to_previous"] = new
        self.split_of = {int(o): s for s in SPLITS for o in split_origins(data, s)}
        self.acc: defaultdict = defaultdict(MetricAccumulator)  # (split, cohort, h)
        self.daily: defaultdict = defaultdict(MetricAccumulator)  # (cohort, day)

    def is_evaluated(self, origin: int) -> bool:
        """Return whether ``origin`` is evaluated.

        Windows crossing a split boundary are not, as in the benchmark.
        """
        return origin in self.split_of

    def add(
        self,
        origins: np.ndarray,
        prediction: np.ndarray,
        target: np.ndarray,
        observed: np.ndarray,
    ) -> None:
        """Record predictions.

        Args:
            origins: Evaluated origins, shape ``[B]``.
            prediction: Predictions, shape ``[B, N, 12]``.
            target: Targets, shape ``[B, N, 12]``.
            observed: Observation mask, shape ``[B, N, 12]``.
        """
        splits = np.array([self.split_of[int(o)] for o in origins])
        days = origins // SLOTS_PER_DAY
        for name, idx in self.cohorts.items():
            p, y, m = prediction[:, idx], target[:, idx], observed[:, idx]
            for split in np.unique(splits):
                r = splits == split
                for h in HORIZONS:
                    acc = self.acc[(str(split), name, h)]
                    acc.update(p[r][..., :h], y[r][..., :h], m[r][..., :h])
            for day in np.unique(days):
                r = days == day
                self.daily[(name, int(day))].update(p[r], y[r], m[r])

    def result(self) -> dict:
        """Return ``metrics[cohort][split][horizon]`` and ``daily_MAE[cohort][day]``.

        ``split`` also includes ``all_splits``, which pools the three splits.
        """
        metrics, daily = {}, {}
        for name in self.cohorts:
            metrics[name] = {
                s: {str(h): self.acc[(s, name, h)].result() for h in HORIZONS} for s in SPLITS
            }
            metrics[name]["all_splits"] = {}
            for h in HORIZONS:
                pooled = MetricAccumulator()
                for s in SPLITS:
                    pooled.merge(self.acc[(s, name, h)])
                metrics[name]["all_splits"][str(h)] = pooled.result()
            daily[name] = {
                str(d): a.result()["MAE"] for (n, d), a in sorted(self.daily.items()) if n == name
            }
        return {"metrics": metrics, "daily_MAE": daily}


PERIODS = {"train+val": ("train", "val"), "test": ("test",), "all_splits": SPLITS}
GROUPS = ("all", "existing", "new")
METRIC_NAMES = ("MAE", "RMSE", "MAPE")


def _pooled_sums(metrics: dict, splits: tuple[str, ...]) -> np.ndarray:
    """Pool the horizon-12 metrics of ``splits`` back into sums.

    Returns:
        ``[observations, MAPE samples, sum of absolute errors, sum of squared
        errors, sum of relative errors]``.
    """

    def get(split: str, key: str) -> float:
        return metrics[split]["12"][key]

    n = sum(get(s, "observed_count") for s in splits)
    k = sum(get(s, "mape_count") for s in splits)
    return np.array(
        [
            n,
            k,
            sum(get(s, "MAE") * get(s, "observed_count") for s in splits if get(s, "MAE")),
            sum(get(s, "RMSE") ** 2 * get(s, "observed_count") for s in splits if get(s, "RMSE")),
            sum(get(s, "MAPE") / 100 * get(s, "mape_count") for s in splits if get(s, "MAPE")),
        ],
        dtype=np.float64,
    )


def _from_sums(v: np.ndarray) -> dict | None:
    """Turn the sums of :func:`_pooled_sums` into metrics; ``None`` without observations."""
    if v[0] == 0:
        return None
    return {
        "MAE": float(v[2] / v[0]),
        "RMSE": float((v[3] / v[0]) ** 0.5),
        "MAPE": float(100 * v[4] / v[1]) if v[1] else None,
    }


def year_summary(year_metrics: dict) -> dict:
    """Summarize one year by period and sensor group.

    Args:
        year_metrics: ``metrics`` of :meth:`YearRecorder.result`.

    Returns:
        ``summary[period][group]`` with MAE, RMSE, and MAPE over horizons 1 to
        12, or ``None`` for a group without observations. Periods are
        ``train+val``, ``test``, and ``all_splits``; groups are ``all``,
        ``existing`` (present in the previous year), and ``new``.
    """
    summary = {}
    for period, splits in PERIODS.items():
        total = _pooled_sums(year_metrics["all"], splits)
        new = np.zeros_like(total)
        if "new_to_previous" in year_metrics:
            new = _pooled_sums(year_metrics["new_to_previous"], splits)
        summary[period] = {
            "all": _from_sums(total),
            "existing": _from_sums(total - new),
            "new": _from_sums(new),
        }
    return summary


def run_summary(years: list[dict]) -> dict:
    """Average :func:`year_summary` over years with equal weight.

    Years without a value (a group without observations) are left out.

    Args:
        years: ``years`` of a result file; each item has ``metrics``.

    Returns:
        ``summary[period][group][metric]``, ``None`` if no year has a value.
    """
    per_year = [year_summary(y["metrics"]) for y in years]
    summary: dict = {}
    for period in PERIODS:
        summary[period] = {}
        for group in GROUPS:
            values = {}
            for name in METRIC_NAMES:
                found = [
                    s[period][group][name]
                    for s in per_year
                    if s[period][group] is not None and s[period][group][name] is not None
                ]
                values[name] = float(np.mean(found)) if found else None
            summary[period][group] = values
    return summary
