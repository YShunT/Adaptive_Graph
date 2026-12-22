# Adaptive-Graph

An implementation of a method that keeps forecasting traffic volume on a road network whose sensors are added and removed, **without retraining the predictor**.
By updating the graph between sensors every 5 minutes during operation, it follows a sensor network that changes from year to year.

## Task

- **Traffic forecasting**: from each sensor's traffic volume over the last hour (12 steps at 5-minute intervals), predict the next hour (12 steps).
- **Changing sensor network**: sensors are added, removed and reactivated every year. In PEMS03, the number of sensors grows from 174 in 2001 to 1,859 in 2025.
- **Evaluation protocol**: pretrain on the 2001 data, then forecast the 24 years from 2002 to 2025 in time order. A forecast may use only the ground truth that has arrived by that time.

The data are [EvoXXLTraffic](https://huggingface.co/datasets/yind7/EvoXXLTraffic) (PEMS03, the first 31 days of each year).

## Proposed method

```text
X (last 12 steps) ──▶ MLP g_φ ──▶ predictor h_θ ──▶ Ŷ (next 12 steps)
                                       ▲
E (sensor embeddings) ──▶ S(E) = softmax(ReLU(EEᵀ))
```

- **Predictor h_θ** (3,308 parameters): GCN, a 1D convolution along the feature axis, then GCN. It has the same structure as the baselines. After training in 2001 it is **frozen** and never retrained.
- **Graph S(E)**: built from an 8-dimensional embedding E of each sensor (softmax over each row). It is **updated every 5 minutes** during operation.
- **MLP g_φ** (112 parameters): corrects the input (12→4→12, with a residual connection). All sensors share the same weights, and it is **updated every 5 minutes** during operation.
- **Online updates**: every 5 minutes, without pauses, the method does the following three things.
  1. Add the input–target pairs whose ground truth is complete to a buffer holding the most recent week (2,016 pairs).
  2. Draw 8 pairs from the buffer and update E and φ once (Adam, learning rate 1e-3, MAE).
  3. Predict the next 12 steps.
- **Added and removed sensors**: only the rows of E change.
  - A new sensor's embedding is the weighted mean of the embeddings of the 5 nearest known sensors by distance.
  - A removed sensor's embedding is stored and used again when the sensor is reactivated.

## Results

MAE on PEMS03: the per-year MAE for 2002–2025 averaged with equal weight, then averaged over 5 seeds.

| Method | Train/val period | Test period |
|---|---:|---:|
| Pretrain | 18.66 | 19.01 |
| Retrain | 14.17 | 14.23 |
| Online-AN | 13.79 | 13.73 |
| Online-NN | 15.26 | 15.48 |
| TrafficStream | 14.08 | 14.08 |
| EAC | 17.27 | 14.36 |
| ST-TTC | 13.99 | 14.16 |
| **Proposed** | **13.32** | **13.32** |

- Each year's data are split in time order into train, validation and test periods (60%, 20%, 20%). Baselines that retrain every year do so at the end of the validation period (around day 25 of each year).
  - **Train/val period**: the baselines predict with the model trained up to the previous year.
  - **Test period**: right after the baselines have retrained on that year's data.
- The proposed method never retrains the predictor. Even so, its error is lower than all seven baselines in both periods.

### Ablation

MAE when parts of the proposed method are removed or the way it updates is changed.

| Setting | Description | Train/val period | Test period |
|---|---|---:|---:|
| **Proposed** | Update the graph and the MLP every 5 minutes, without pauses | **13.32** | **13.32** |
| w/o MLP | Remove the MLP and update only the graph | 13.70 | 13.75 |
| w/o graph update | Keep the graph fixed as it was after pretraining and update only the MLP | 14.14 | 14.36 |
| w/o online update | Update neither the graph nor the MLP | 14.87 | 15.17 |
| w/ distance graph | Replace the graph with a distance-based graph and update only the MLP | 14.05 | 14.25 |
| w/ predictor update | Use the distance-based graph and update the predictor instead of the graph and the MLP | 13.41 | 13.49 |
| w/ pauses | Use the same buffer, but do not update in the 2nd and 4th weeks of each year | 13.45 | 13.50 |

## Setup

```bash
git clone <this repository>
cd Adaptive-Graph
uv sync
```

### Data

Download the EvoXXLTraffic PEMS03 `caches/` (2001–2025, 50 files) from a pinned commit on Hugging Face.

```bash
cd datasets/pems03_2001_2025
R=05ce703928ca2934df80d1e678cd4d06f2d021c0
U=https://huggingface.co/datasets/yind7/EvoXXLTraffic/resolve/$R
awk '{print $2}' SHA256SUMS | while read -r f; do
  mkdir -p "$(dirname "$f")" && curl -fL -o "$f" "$U/$f"
done
sha256sum -c SHA256SUMS   # all 50 lines should say OK (on macOS: shasum -a 256 -c)
cd ../..
```

The files are placed at `datasets/pems03_2001_2025/caches/pems03/<year>/{data,graph}.npz`. See [datasets/pems03_2001_2025/README.md](datasets/pems03_2001_2025/README.md) for their contents.

## Data and code sources

- Data: EvoXXLTraffic (Du Yin et al., arXiv:2605.29768). [Hugging Face `yind7/EvoXXLTraffic`](https://huggingface.co/datasets/yind7/EvoXXLTraffic), CC BY-NC 4.0. The original traffic records come from California PeMS (https://pems.dot.ca.gov/).
- Baselines: reimplemented following the public EvoXXLTraffic code ([cruiseresearchgroup/TSAS26-EvoXXLTraffic](https://github.com/cruiseresearchgroup/TSAS26-EvoXXLTraffic), MIT License). Their settings match its official configuration files (`benchmark_release/manifests`).

## License

The code in this repository is released under the [MIT License](LICENSE). The parts reimplemented from the public EvoXXLTraffic code and the sources of the baselines are listed in [NOTICE](NOTICE). The data are not included in this repository and are subject to CC BY-NC 4.0.
