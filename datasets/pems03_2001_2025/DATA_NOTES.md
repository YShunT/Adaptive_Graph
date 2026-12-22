# File contents (one year = one file)

`caches/pems03/<year>/data.npz` and `graph.npz` can be read with `np.load(..., allow_pickle=False)` (no pickle needed). N is the number of sensors in that year; every year has 8,928 slots.

## `data.npz`

|Key|Shape|Contents|
|---|---|---|
|`y`|[8928, N] float32|Ground truth (raw traffic volume, vehicles per 5 minutes). Where there is no ground truth the value is 0, so use `observed`|
|`observed`|[8928, N] bool|Where the ground truth can be used (a record exists and the volume is finite)|
|`x`|[8928, N] float32|Input. Z-scored and forward-filled with past values only (no future values). Where a sensor was never observed, the train mean|
|`available`|[8928, N] bool|Whether the input is a real value|
|`sensor_ids`|[N] int64|Station IDs in column order (shared across years)|
|`timestamps`|[8928] int64|Time of each slot (seconds in PeMS local time, not UTC)|
|`bounds`|[4] int64|`[0, 5356, 7142, 8928]` = train / val / test (60/20/20)|
|`record_present`, `flow_reported`, `percent_observed`|[8928, N]|PeMS quality fields. `percent_observed` is the share of the value that PeMS directly observed (the rest is imputed by PeMS)|
|`metadata`|string (JSON)|How the file was built. The standardization mean and standard deviation (`scaler_mean`, `scaler_std`) are computed **from observed values in the train period only**|

## `graph.npz`

|Key|Contents|
|---|---|
|`x`|[N, N] Gaussian kernel of the (Haversine) distance between sensors. Values below 0.1 are set to 0, and the diagonal is 0|
|`sensor_ids`|Same column order as `data.npz`|
|`metadata`|string (JSON), how the graph was built|

## Notes on use

- In evaluation, always restrict the ground truth with `observed` (the zeros in `y` include placeholders for missing values).
- `observed` means that a published value exists. It includes values imputed by PeMS, so it does not mean direct observation.
- `x` is standardized with the train-period statistics of its own year, so predicting the start of the train period with it uses future statistics. When predicting all 31 days online, re-standardize the input with fixed statistics. This repository undoes the per-year standardization with the `metadata` statistics and re-standardizes `x` (`src/adaptive_graph/data.py`): the proposed method uses the 2001 train-period statistics (mean 121.5, standard deviation 146.5) for every year, and the baselines use those of the year they were last trained on.
