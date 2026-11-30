# Soil moisture prediction: PGDL

This repository contains model for four soil moisture layers plus latent and sensible heat flux. **PGDL** applies a physics update to learned coefficients;

## Layout

- `archs/backbone.py`: shared window-attention backbone.
- `archs/models.py`: `PGDLModel`
- `APIs/dataset.py`: `.pt` or NetCDF loading and normalization.
- `Train/train.py`: single-GPU, CPU, or `torchrun` distributed training.
- `Infer/infer_sm.py`: one-step NetCDF predictions.
- `Infer/infer_sm_re.py`: autoregressive Zarr predictions.
- `Config/train.json`: model and optimization settings.
- `Config/variables.json`: input/target order and normalization statistics.

## Setup

Use a Python environment with a PyTorch build appropriate for your CUDA driver (or CPU). Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The bundled normalization statistics belong to the original training dataset. Recompute or replace `Config/variables.json` when using different data. The selected input order is four soil moisture layers, precipitation, and six meteorological variables. The output order is four soil moisture layers, latent heat, and sensible heat. Input tensors have 11 channels and targets have 6 channels, both at 144 × 360 pixels with the supplied configuration. Each sample also needs a spatial mask and date fields (or a time coordinate).

## Train

```bash
MODEL=pgdl TRAIN_DATA=/path/to/train.pt VAL_DATA=/path/to/val.pt bash scripts/train.sh
```

Set `GPUS=4` to launch four local workers with `torchrun`. `OUTPUT_DIR` and `RUN_NAME` are optional. Pass additional trainer arguments after the script name, for example `--Resume /path/to/checkpoint.pth`. The best validation checkpoint is written under `OUTPUT_DIR/checkpoints/`; logs are written under `OUTPUT_DIR/Logs/`. Use independent output directories for the two model variants.

For an existing cluster, call the same script from your own scheduler job after activating your Python environment. No cluster account, partition, CUDA path, data path, or checkpoint path is embedded here.

## Inference

```bash
MODEL=pgdl DATA=/path/to/test.pt CHECKPOINT=/path/to/pgdl.pth OUTPUT=/path/to/prediction.nc bash scripts/infer.sh
MODEL=pgdl DATA=/path/to/test.pt CHECKPOINT=/path/to/pgdl.pth OUTPUT=/path/to/rollout.zarr RE_STEPS=240 bash scripts/infer_rollout.sh
```


## Checkpoint compatibility

The shared backbone and model wrapper retain the original parameter names and output dimensions. Existing PGDL checkpoints from `src_phy_mmap_github` checkpoints from `src_nophy_github` should load with the corresponding `--model` choice, provided the model settings match. The published configuration specifies `idx_p: 4` and `idx_sm4: 3`, so the original scripts also used the correct channels with this configuration. The release passes both indices explicitly and uses `4` as the precipitation fallback; this prevents a channel mix-up only if a future configuration omits `idx_p` or changes the soil moisture channel order.

## Data and reproducibility

Input `.pt` packs must contain `input`, `target`, and `mask`; optional `year`, `month`, `day`, `hour`, and `time` fields supply timestamps. NetCDF files must contain `input`, `target`, `mask`, and `time`. The dataset code can match NetCDF channel coordinates to names in `Config/variables.json`; `.pt` files should already use the configured input order. Validation data should be a separate time period. The code does not bundle training data, learned weights, or the original cluster's private paths.

The current training script saves the best validation checkpoint and does not implement active early stopping. Full training and checkpoint loading require an environment with the listed dependencies and representative data.
