# Satellite-Derived Bathymetry (SDB) — Deep Learning Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-BA0C2F.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![tests](https://github.com/buckai-observatory/DL_bathy/actions/workflows/tests.yml/badge.svg)](https://github.com/buckai-observatory/DL_bathy/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21845181.svg)](https://doi.org/10.5281/zenodo.21845181)
[![Documentation website](https://img.shields.io/badge/documentation-website-0A7BBB.svg?style=flat-square)](https://buckai-observatory.org/DL_bathy/)
[![BuckAI Observatory](https://img.shields.io/badge/BuckAI-Observatory-BA0C2F.svg?style=flat-square)](https://ai-observatory.osu.edu)

A two-step pipeline for training a deep learning model to estimate shallow-water bathymetry from Sentinel-2 multispectral imagery using available bathymetric measurements as ground truth.

Documentation website, with the API reference generated from the docstrings: <https://buckai-observatory.org/DL_bathy/>

---

## Data availability

`Ground_Truth.zip` contains open bathymetry ground truth (Great Barrier Reef).
It is a subset of a public depth model from Geoscience Australia:

> Beaman, R. J. (2017). *AusBathyTopo (Great Barrier Reef) 30m 2017 - A
> regional-scale depth model (20170025C)*, version of 10 November 2020, grid
> Great Barrier Reef A. Geoscience Australia, Canberra.
> <https://doi.org/10.4225/25/5a207b36022d2>

The data are © Commonwealth of Australia (Geoscience Australia) and licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The MIT
license of this repository does not cover `Ground_Truth.zip`; see
[`Ground_Truth_LICENSE.md`](Ground_Truth_LICENSE.md) for its license and the
notices that come with the source. The data are not for navigation.

The three rasters in the zip were made from grid A as follows:

- cut to the area 145.14–145.66° E, 14.26–14.56° S on the source's own
  0.0003° (about 30 m) WGS 84 grid, without resampling;
- every cell outside 0 to −30 m set to no data (NaN);
- divided into three separate zones for training (south-west), validation
  (north) and testing (south-east);
- left in the source's vertical datum, which approximates mean sea level
  (no conversion to EGM2008).

Confidential/proprietary data used elsewhere in the associated paper has been
removed and is not included in this repository.

---

## Citation

This code was developed to support the following paper. If you use this code or build upon it, please cite:

> Hsu, H.-J., & Moortgat, J. (2026). *From Local Training to Large-Scale Mapping: A Comparative Assessment of Machine Learning and Deep Learning for Transferable Satellite-Derived Bathymetry*. Remote Sensing, 18(11), 1768. https://doi.org/10.3390/rs18111768

DL_bathy implements the paper's deep-learning models. The paper's Random
Forest baseline is not part of this software; its results are reported in
the paper only.

BibTeX:

```bibtex
@article{hsu_moortgat_sdb,
  author    = {Hsu, Hsiao-Jou and Moortgat, Joachim},
  title     = {From Local Training to Large-Scale Mapping: A Comparative Assessment
               of Machine Learning and Deep Learning for Transferable
               Satellite-Derived Bathymetry},
  journal   = {Remote Sensing},
  volume    = {18},
  number    = {11},
  pages     = {1768},
  year      = {2026},
  doi       = {10.3390/rs18111768},
  publisher = {MDPI}
}
```


---

## Overview

Two ways to use this repository:

- **Inference-only path** (no training, no ground truth needed): use
  the pretrained weights hosted on the Hugging Face Hub
  ([`BuckAIObservatory/dl-bathy-weights`](https://huggingface.co/BuckAIObservatory/dl-bathy-weights)) to run
  bathymetry prediction on any Sentinel-2 tile via the top-level
  `dl_bathy.inference` module. The Colab-ready notebook
  [`notebooks/dl_bathy_demo.ipynb`](notebooks/dl_bathy_demo.ipynb) walks
  through fetching a scene, running the model, and comparing the
  prediction to the public ground-truth subset in `Ground_Truth.zip` —
  end-to-end, ~10 minutes on a Colab CPU runtime.
- **Full training path** (bring your own ground truth): the two-step
  training pipeline below prepares patches from a LiDAR reference
  raster and trains a new DeepLabV3+ model against them.

| Step | Command / module | Purpose |
|------|--------|---------|
| Inference | `dl_bathy.inference` | Load pretrained weights from the [HF Hub](https://huggingface.co/BuckAIObservatory/dl-bathy-weights), predict depths on Sentinel-2 imagery |
| 1 | `sdb split` | Prepare, align, split, balance, and (optionally) augment training patches |
| 2 | `sdb train` | Train a DeepLabV3+ model, evaluate on the test set, and save predictions |

### Inference-only quickstart

Install with `pip install -e ".[inference,fetch]"` in a clone of this
repository, or `pip install "dl-bathy[inference,fetch] @ git+https://github.com/buckai-observatory/DL_bathy"`.

```python
from dl_bathy.inference import predict_from_geoai_datacubes

depths, meta = predict_from_geoai_datacubes(
    aoi        = [145.14, -14.56, 145.66, -14.26],   # any lon/lat bbox
    time_range = ("2020-06-01", "2020-09-30"),
)
# depths is a (H, W) numpy array of predicted depths in metres.
```

The default model is the ResNet-50 checkpoint. The other three released
checkpoints load by file name and encoder:

```python
from dl_bathy.inference import load_model, predict_from_geoai_datacubes

model = load_model(filename="resnet101/deeplabv3_bathy_final.pth",
                   encoder_name="resnet101")   # see the table below
depths, meta = predict_from_geoai_datacubes(aoi=..., time_range=..., model=model)
```

| Model | `filename` | `encoder_name` | Demo scene RMSE / MAE (0–20 m) |
|---|---|---|---|
| ResNet-50 (default) | `resnet50/deeplabv3_bathy_final.pth` | `resnet50` | 2.49 / 1.74 m |
| ResNet-101 | `resnet101/deeplabv3_bathy_final.pth` | `resnet101` | 2.62 / 1.76 m |
| ConvNeXt-Large | `deeplabv3_bathy_final.pth` | `tu-convnext_large` | 3.00 / 1.86 m |
| EfficientNet-B4 | `efficientnet_b4/deeplabv3_bathy_final.pth` | `efficientnet-b4` | 4.05 / 2.65 m |

The demo-scene errors score one full Sentinel-2 scene (19 August 2020)
against the public ground truth, to illustrate the pipeline. They are not
the held-out test evaluation reported in Hsu & Moortgat (2026); see
[`MODEL_CARD.md`](MODEL_CARD.md) for how they were computed.

Note the folder `efficientnet_b4` (underscore) versus the encoder name
`efficientnet-b4` (hyphen). The default follows the paper's within-region
results (Hsu & Moortgat, 2026, Table 2); ConvNeXt-Large was the default
before v0.2.0.

See [`MODEL_CARD.md`](MODEL_CARD.md) for a full description of the
pretrained model — architecture, training data, intended use,
out-of-scope cautions, and evaluation metrics.

---

## Requirements

### Python packages

```
numpy pandas matplotlib scipy scikit-image
rasterio
geoai-datacubes
torch torchvision
segmentation-models-pytorch
pyTMD
huggingface_hub
```

Install the package from a clone of this repository, choosing the extras you need:

```bash
pip install -e ".[all]"              # everything: training, inference, geoai-datacubes fetch, pyTMD tides
pip install -e ".[train]"            # `sdb split` + `sdb train` with local scenes and no tide model
pip install -e ".[inference,fetch]"  # dl_bathy.inference, fetching Sentinel-2 for you (the quickstart above)
pip install -e ".[inference]"        # dl_bathy.inference on Sentinel-2 imagery you already have
pip install -e .                     # `sdb split` only (local scenes, custom or no tides)
```

Extras: `train` (PyTorch, segmentation-models-pytorch), `inference` (adds
`huggingface_hub`), `fetch` (`geoai-datacubes`), `tide` (`pyTMD`, `h5py`), `dev` (`pytest`).
On a GPU cluster, install the PyTorch build matching your CUDA version first.

The previous requirements files still work:

```bash
pip install -r requirements.txt            # full pipeline (step1 + step2 + inference)
pip install -r requirements-inference.txt  # dl_bathy.inference only, no GDAL/pyTMD
pip install -r requirements-test.txt       # test suite, same as pip install -e ".[train,dev]"
```

### Reproducible environment with pixi

[pixi](https://pixi.sh) installs the exact package versions recorded in
`pixi.lock`, the same on macOS (Apple silicon and Intel), Linux and Windows.
It needs no Python or conda installed beforehand. Continuous integration
installs this environment on all four systems and runs the test suite in it.

```bash
# install pixi once: https://pixi.sh/latest/#installation
git clone https://github.com/buckai-observatory/DL_bathy.git
cd DL_bathy
pixi run --locked -e test test       # installs the environment, then runs the test suite
pixi run --locked -e notebook lab    # opens the demo notebook in JupyterLab
pixi shell --locked                  # a shell in the environment, with the `sdb` command
```

`--locked` makes pixi stop with an error if `pyproject.toml` and `pixi.lock`
disagree, instead of quietly solving a new environment. The environment has
everything in the `[all]` extra: training, inference, fetching with
geoai-datacubes, and pyTMD for tides. PyTorch is built without CUDA: it
runs on the CPU, and on Apple silicon Macs also on the GPU (MPS). For training on a GPU, use the pip install above with the PyTorch
build that matches your CUDA version. On Windows, clone into a short folder
such as `C:\work\DL_bathy`: some package paths are long, and Windows limits
paths to 260 characters unless long paths are enabled.

`huggingface_hub` is only required for the **inference-only** entry
point (`dl_bathy.inference`), which downloads the pretrained model weights
from the Hugging Face Hub. The training commands (`sdb split`,
`sdb train`) do not need it.

[`geoai-datacubes`](https://github.com/buckai-observatory/geoai-datacubes)
is a sibling BuckAI Observatory package that DL_bathy uses to fetch
Sentinel-2 L2A imagery (including the SCL cloud/water mask) over any
AOI and time range, with no external accounts required.

### Tide model data (optional)

Step 1 defaults to predicting tide heights with
[`pyTMD`](https://pytmd.readthedocs.io/) using the **EOT20** global ocean
tide model (Hart-Davis et al., 2021). pyTMD is pure Python and pip-installable,
but EOT20's constituent files (~2 GB) are not bundled with pyTMD and must
be downloaded once:

1. Download the EOT20 archive from
   [SEANOE](https://doi.org/10.17882/79489) (open access, no account
   required). It contains `ocean_tides.zip` and `load_tides.zip`; only
   `ocean_tides.zip` is needed.
2. Unzip `ocean_tides.zip` so the files sit at
   `<directory>/EOT20/ocean_tides/*_ocean_eot20.nc` and point
   `TIDE_MODEL_DIRECTORY` in the `split` section of your config at `<directory>`
   (leave it as `None` to use pyTMD's default cache directory instead).

If you don't need tide model data at all, set `TIDE_SOURCE: custom` to
supply your own pre-computed tide grids, or `TIDE_SOURCE: none` to skip
tidal correction — see the note at the end of this README.

---

## Setup

All settings live in one YAML file with a `split` section (Step 1) and a
`train` section (Step 2). Write an example that lists every setting with
its default:

```bash
sdb init-config dl_bathy_config.yml
```

Settings you leave out take their defaults, which match the original
scripts. Relative paths are resolved against the folder containing the
config file. Unknown setting names are reported as errors.

### 1. Configure tide correction

In the `split` section, choose how Step 1 computes tide heights:

```yaml
split:
  TIDE_SOURCE: pytmd            # pytmd | custom | none
  TIDE_MODEL_NAME: EOT20        # any ocean tide model supported by pyTMD
  TIDE_MODEL_DIRECTORY: null    # dir with EOT20 files; null = pyTMD default cache
  CUSTOM_TIDE_DIR: custom_tide  # only used when TIDE_SOURCE is custom
```

- **`'pytmd'` (default)** — predicts tide height per scene with pyTMD/EOT20.
  Requires the EOT20 data described above.
- **`'custom'`** — bring-your-own tidal correction. Place one single-band
  GeoTIFF per Sentinel-2 scene in `CUSTOM_TIDE_DIR`, named
  `tide_<acquisition:%Y%m%d_%H%M%S>.tif`, covering the same extent/CRS as
  that scene (metres, positive = higher sea level). Useful if you already
  have tide predictions from another model (e.g. FES2014, DTU23, a local
  tide gauge) or want to reuse this repository's pre-pyTMD DTU23 workflow.
- **`'none'`** — skip tidal correction entirely (tide height = 0 m
  everywhere).

The tide height is subtracted from the LiDAR depths (negative below mean sea
level), so each training label is the depth below the sea surface at the
moment the Sentinel-2 image was taken. Predictions are therefore depths below
the sea surface at the image's acquisition time; add that time's tide height to
refer them back to mean sea level. Before v0.2.0 the tide was added instead
(issue #47); the released weights were trained that way, which at the demo site
shifts depths by about 0.1 m.

### 2. Choose a data-acquisition mode

Step 1 supports two `DATA_SOURCE` modes for the Sentinel-2 imagery,
set in the `split` section:

- **`DATA_SOURCE = 'geoai_datacubes'` (default)** — auto-fetch S2 L2A
  scenes over the AOI + time window using the `geoai-datacubes`
  package (`pip install -e ".[fetch]"`). No credentials, no manual
  downloads. Set the AOI and time range:

  ```yaml
  split:
    AOI: [145.14, -14.56, 145.66, -14.26]   # lon_min, lat_min, lon_max, lat_max
    TIME_RANGE: ["2020-06-01", "2020-09-30"]
    MAX_CLOUD_COVERAGE: 0.20
    FETCH_RESOLUTION_M: 10
  ```

  Fetched scenes land under `sentinel_images_L2A_fetched/` (setting
  `fetch_dir`) next to the config file.

- **`DATA_SOURCE = 'local_scenes'`** — bring-your-own pre-downloaded
  scenes from `LOCAL_SCENES_DIR`. Each scene must be a **13-band L2A
  GeoTIFF**: bands 1–12 = B01–B12, band 13 = SCL. This matches what
  `geoai-datacubes` writes by default; other downloaders that omit
  SCL are not supported by this mode.

### 3. Organise your input data

Only one required file: the LiDAR reference GeoTIFF (setting
`lidar_file`, relative to the config file).
The Sentinel-2 imagery is either auto-fetched (`geoai_datacubes` mode)
or read from `LOCAL_SCENES_DIR` (`local_scenes` mode).

```
project/
├── dl_bathy_config.yml
└── reference.tif   ← LiDAR ground-truth GeoTIFF
```

For L1C imagery, place scenes in `Dongsha_s2_img/` (setting `l1c_dir`) and set
`Sentinel2_level: L1C`. The L1C path is legacy and does not
support the `DATA_SOURCE` modes above; it reads directly from
`Dongsha_s2_img/`.

#### Example: the public `Ground_Truth.zip`

`Ground_Truth.zip` holds three rasters of the same Great Barrier Reef area,
already divided into spatially separate training, validation and test zones
(`..._T55LCE_train.tif`, `..._val.tif`, `..._test.tif`), as in the paper's
spatially continuous splitting. `lidar_file` takes one raster, so run
`sdb split` once per raster, each time sending all of its patches to one
split, into the same `output_dir`:

| Raster | `lidar_file` | `train_ratio` | `val_ratio` | Patches go to |
|---|---|---|---|---|
| train | `Ground_Truth/..._T55LCE_train.tif` | `1.0` | `0.0` | `Data/train/` |
| validation | `Ground_Truth/..._T55LCE_val.tif` | `0.0` | `1.0` | `Data/valid/` |
| test | `Ground_Truth/..._T55LCE_test.tif` | `0.0` | `0.0` | `Data/test/` |

For example, with `unzip Ground_Truth.zip` next to three copies of the
config that differ only in these lines:

```bash
sdb split --config split_train.yml
sdb split --config split_val.yml
sdb split --config split_test.yml
sdb train --config split_train.yml   # the train section reads Data/ as a whole
```

Without the EOT20 tide files (see *Tide model data* above), add
`TIDE_SOURCE: none` to the `split` section. With the defaults
(`train_ratio: 1.0`, `val_ratio: 0.0`) a single run puts every patch in
`train/` and leaves the test set empty.

---

## Usage

### Step 1 — Patch preparation

```bash
sdb split --config dl_bathy_config.yml
```

Scenes that fail (unreadable file, missing tide model, ...) are reported and skipped, with a summary at the end. If no scene produces any patches, `sdb split` exits with status 1 and shows the first error.

Key settings (`split` section; see `sdb init-config` for all of them):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DATA_SOURCE` | `'geoai_datacubes'` | `'geoai_datacubes'` (auto-fetch S2 + SCL) or `'local_scenes'` (BYO pre-downloaded 13-band L2A GeoTIFFs) |
| `AOI` | `[145.14, -14.56, 145.66, -14.26]` | WGS84 bbox `(lon_min, lat_min, lon_max, lat_max)`; used when `DATA_SOURCE='geoai_datacubes'` |
| `TIME_RANGE` | `('2020-06-01', '2020-09-30')` | ISO date window; used when `DATA_SOURCE='geoai_datacubes'` |
| `MAX_CLOUD_COVERAGE` | `0.20` | Scene-level cloud filter (0–1); used when `DATA_SOURCE='geoai_datacubes'` |
| `FETCH_RESOLUTION_M` | `10` | Output pixel size in metres; used when `DATA_SOURCE='geoai_datacubes'` |
| `LOCAL_SCENES_DIR` | `'sentinel_images_L2A'` | Folder of pre-downloaded scenes; used when `DATA_SOURCE='local_scenes'` |
| `Sentinel2_level` | `'L2A'` | `'L1C'` or `'L2A'` (the `DATA_SOURCE` modes are L2A-only; `'L1C'` uses the legacy `Dongsha_s2_img/` path) |
| `split_strategy` | `'consistent_spatial'` | `'per_image'` or `'consistent_spatial'` (recommended to prevent data leakage; buffers out patches near split boundaries when `stride < patch_size`, see issue #10) |
| `valid_pixel_threshold` | `0.1` | Minimum fraction of valid pixels per patch |
| `strict_nan_filter` | `False` | Discard patches with any NaN in the LiDAR target |
| `train_ratio` / `val_ratio` | `1.0` / `0.0` | Train/val split fractions (test = remainder); set both to `0.0` for inference-only sites |
| `patch_size` | `512` | Square patch side length (pixels) |
| `stride_value` | `256` | Sliding-window stride (pixels) |
| `Logcube` | `True` | Apply log-transform to Sentinel-2 reflectance |
| `apply_augmentation` | `True` | Enable rotation and flip augmentation |

**Outputs** (inside `Data/`, setting `output_dir`):

```
train/          valid/          test/
train_balanced/ valid_balanced/ test_balanced/   (only if apply_balance)
train_aug/      valid_aug/      test_aug/        (only if apply_augmentation)
*_Patches_Mask_split.jpg           ← Split visualisation (unbalanced)
*_Patches_Mask_balanced.jpg        ← Split visualisation (balanced, if apply_balance)
cloud_removal_counts.csv           ← Per scene: Date (YYYYMMDD) and Non_water_pixels_masked
```

`cloud_removal_counts.csv` counts, for each scene, the pixels masked out
because their SCL class is not water (6). That includes land as well as
cloud, cloud shadow and other classes, so it is not a cloud count.

Each GeoTIFF patch contains **14 bands**:
- Bands 1–12: Sentinel-2 reflectance (log-scaled if `Logcube=True`)
- Band 13: LiDAR depth (metres, NaN where invalid)
- Band 14: Validity mask (1 = valid, 0 = invalid)

---

### Step 2 — Training and inference

```bash
sdb train --config dl_bathy_config.yml
```

Training runs on a CUDA GPU when one is available (all visible GPUs, see
*Multi-GPU Training*), otherwise on Apple silicon's GPU (MPS), otherwise on
the CPU. The device is chosen automatically and printed at the start of the
log; there is no setting to force the CPU on a Mac with MPS.

Key settings (`train` section):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `TrainingDataPath` | `"Data"` | Path to patches from Step 1 |
| `encoder_weights` | `"imagenet"` | Pre-trained encoder weights; `null` trains from scratch without downloading |
| `Model_mode` | `"tu-convnext_large"` | Backbone: `tu-convnext_large`, `efficientnet-b4`, `resnet101`, `resnet50` |
| `loss_type` | `"swf"` | Loss: `sse` (RMSE), `mae`, `rpe`, `swf` (depth-weighted), `huber` |
| `num_epochs` | `1000` | Max epochs (early stopping will terminate sooner) |
| `batch_size` | `16` | Batch size per GPU |
| `lr` | `1e-4` | Initial learning rate |
| `earlystop_patience` | `10` | Epochs without improvement before stopping. With no validation patches (e.g. the default `val_ratio: 0.0`), early stopping is off, the learning-rate schedule follows the training metric, and the final model is saved as `best_model.pth` |
| `depth_type` | `"shallow"` | `"shallow"` (train on depths shallower than `depth_threshold`, i.e. 0–20 m by default, as in the paper) or `"deep"` (deeper than it) |
| `depth_threshold` | `20` | Depth boundary (m) for deep/shallow classification |
| `test_depth_range` | `[-20, -0.01]` | `[deepest, shallowest]` depth (m) scored in the test metrics; test pixels outside it are excluded (on top of the `depth_type` filter — must overlap the range `depth_type`/`depth_threshold` keeps, or nothing gets scored). The range is written to the `Eval_depth_min_m` / `Eval_depth_max_m` columns of the metrics CSVs |

Training still defaults to ConvNeXt-Large (`tu-convnext_large`), the training
default since v0.1.0. Release v0.2.0 changed only the inference default, to
ResNet-50, which had the lowest within-region test RMSE in Hsu & Moortgat
(2026, Table 2). To train that backbone, set `Model_mode: "resnet50"`.

**Outputs** (inside `Model_output/`, setting `LiDAR_Model`):

```
best_model.pth                    ← Best checkpoint (monitored metric)
deeplabv3_bathy_final.pth         ← Final epoch checkpoint
metadata.json                     ← Run configuration and results summary
training_metrics.csv              ← Per-epoch RMSE / MAE / SWF / RPE / LR
training_curves.png               ← Training vs validation metric plots
hyperparams_<timestamp>.txt       ← Logged hyperparameters
predictions/
  *_pred.tif                      ← Predicted depth GeoTIFFs
  *_full.png                      ← GT / Pred / Error visualisation (full range)
  *_within3m.png                  ← Visualisation for depths 0–3 m
  prediction_metrics.csv          ← Per-patch + overall metrics (full range)
  within3m_prediction_metrics.csv ← Per-patch + overall metrics (0–3 m)
  Scatter_full.png                ← Scatter plot: predicted vs ground truth
  Scatter_within3m.png
console_output_step2.log
```

---

## Loss Functions

| Key | Description |
|-----|-------------|
| `sse` | Mean squared error (equivalent to RMSE minimisation) |
| `mae` | Mean absolute error |
| `rpe` | Mean relative percentage error |
| `swf` | **Smooth Weight Function** — depth-weighted RMSE. Shallow pixels receive higher weight via `w = 1 + β·exp(−|Z|/Z₀)`. Controlled by `SWF_beta` and `SWF_Z0`. |
| `huber` | Smooth L1 loss — L2 for small errors, L1 for outliers |

These are implemented in [`dl_bathy/losses.py`](dl_bathy/losses.py), independent of the rest
of the training code, so they can be unit-tested without the GDAL /
`geoai-datacubes` / pyTMD dependencies used elsewhere in the pipeline.

---

## Testing

```bash
pip install -e ".[train,dev]"
pytest tests/ -v
```

Tests cover the loss functions, configuration and command line, patch
extraction and splitting, and an end-to-end `sdb split` plus a 1-epoch
CPU `sdb train` on a tiny synthetic scene. They need no network,
`geoai-datacubes`, GDAL build or tide model, and run automatically on
every push and pull request via GitHub Actions
(`.github/workflows/tests.yml`), on Linux and Windows and without
PyTorch for `sdb split`.

### Smoke tests

`tests/` covers the code paths listed above in CI, on synthetic data;
`smoke-tests/` covers the network-dependent, end-to-end inference path (not run in CI, since it
needs live Sentinel-2 fetches and downloads real model weights) — see
[`smoke-tests/README.md`](smoke-tests/README.md).

---

## Multi-GPU Training

DataParallel is enabled automatically when multiple CUDA GPUs are detected. On SLURM clusters, set `SLURM_CPUS_PER_TASK` to control the DataLoader worker count.

---

## Notes

- **Data leakage**: Use `split_strategy = 'consistent_spatial'` (default) to ensure patches from the same geographic location are always assigned to the same split. With overlapping patches (`stride < patch_size`), some patches near split boundaries are discarded rather than risking leakage — see `assign_split` in `dl_bathy/split.py`.
- **Log scaling**: If `Logcube = True` in Step 1, set `scaling_method = "Log_band"` in Step 2 (no additional scaling is applied — the log transform was already applied to the saved patches).
- **Tide correction**: If you don't have EOT20 data (or any tide model) available, set `TIDE_SOURCE = 'none'` in Step 1 to skip tidal correction, or `TIDE_SOURCE = 'custom'` to supply your own tide grids.

---

## License

Released under the [MIT License](LICENSE).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report bugs, request
features, and submit pull requests. Participation is governed by our
[Code of Conduct](CODE_OF_CONDUCT.md).
Each author's role in the software is listed in
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## Citing this software

If you use this code, please cite it — see [CITATION.cff](CITATION.cff) or
the Citation section above.
