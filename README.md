# Smart Weather Deep Learning

Course baselines for two weather tasks: ERA5 temperature downscaling and
Western North Pacific typhoon track prediction. Task-specific data instructions
are in the [Task 1 guide](task1_downscaling/DATA_GUIDE_EN.md), its
[Chinese version](task1_downscaling/DATA_GUIDE.md), and the
[Task 2 guide](task2_typhoon/DATA_GUIDE.md).

## Recorded Task 2 results

The figure summarizes the final held-out storm comparison recorded for this
project. It uses the same storm-based split, 50 epochs, batch size 256, seed 42,
and CUDA device for the trained models.

![Held-out typhoon track errors: persistence 93.94 km mean and 167.80 km at 24 hours; residual GRU 93.59 km mean and 167.39 km at 24 hours. Lower is better.](docs/images/typhoon-track-errors.png)

| Model | Mean Haversine error | 24-hour error |
| --- | ---: | ---: |
| Motion persistence | 93.94 km | 167.80 km |
| Residual kinematic GRU | 93.59 km | 167.39 km |
| Best provided baseline: LSTM | 223.98 km | 294.59 km |

The GRU improves on persistence by 0.35 km in mean error and 0.41 km at 24 hours.
Its result is 130.39 km lower in mean error than the best provided baseline. The
comparison shows that continuing recent motion accounts for most of the gain;
the learned GRU correction adds a smaller improvement. These are results from
one held-out split, not evidence of performance across all basins or seasons.

## Tasks and models

| Task | Data | Included models |
| --- | --- | --- |
| Temperature downscaling | ERA5 2 m temperature (`t2m`), 0.25° target grid with a 1° input grid over China | CNN, LSTM, Transformer, diffusion, GAN, residual U-Net |
| Typhoon track prediction | NOAA IBTrACS v04r00, Western Pacific basin | CNN, LSTM, Transformer, diffusion, GAN, residual kinematic GRU |

Task 1 splits by year: 2010–2017 training, 2018–2019 validation, and 2020 test.
Task 2 keeps all windows from a storm in one split using the `storm_id` method.
Both guides describe dataset preparation and the corresponding evaluation code.

## Setup and reproduction

Install dependencies for the task you plan to run:

```bash
python -m pip install -r task1_downscaling/requirements.txt
# or
python -m pip install -r task2_typhoon/requirements.txt
```

Follow the relevant data guide to download and prepare the source data. Task 1
uses the CDS API for ERA5. Task 2 uses the public IBTrACS CSV and can prepare the
shared storm split with:

```bash
python task2_typhoon/preprocess_ibtracs.py \
  --input data/raw/ibtracs/ibtracs_wp.csv \
  --output-dir data/processed/typhoon \
  --input-len 12 --output-len 4 --split-method storm_id --seed 42
```

Recreate the recorded Task 2 comparison on the prepared split with the
controlled baselines, then train the residual GRU against those baseline
metrics:

```bash
python scripts/run_typhoon_baselines.py \
  --data-dir data/processed/typhoon \
  --output-root outputs/task2_typhoon/baselines \
  --epochs 50 --batch-size 256 --seed 42 --device cuda

python -m task2_typhoon.typhoon_improved \
  --data-dir data/processed/typhoon \
  --baseline-dir outputs/task2_typhoon/baselines \
  --output-dir outputs/task2_typhoon/improved_model \
  --epochs 50 --batch-size 256 --seed 42 --device cuda
```

For a quick Task 1 smoke run, first follow the ERA5 guide and prepare the shared
year split, then run `python scripts/run_downscaling_smoke_tests.py --models cnn`.
Training checkpoints, logs, metrics, and downloaded data are local run artifacts
under the ignored `data/` and `outputs/` directories.

## Data attribution

- ERA5 is produced by ECMWF and distributed through the [Copernicus Climate
  Data Store](https://cds.climate.copernicus.eu/). Follow its [licence terms](https://cds.climate.copernicus.eu/api/v2/terms/static/licence-to-use-copernicus-products.pdf).
- IBTrACS is maintained by NOAA's National Centers for Environmental
  Information. Use the [official archive](https://www.ncei.noaa.gov/products/international-best-track-archive)
  and cite the dataset documentation.
- This code is released under the [MIT License](LICENSE). Data remain subject to
  their providers' terms.
