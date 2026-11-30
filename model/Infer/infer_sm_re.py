import os
import sys
import json
import argparse
import numpy as np
import torch
import xarray as xr
from tqdm import tqdm

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_ROOT = os.path.dirname(THIS_DIR)

if FINAL_ROOT not in sys.path:
    sys.path.insert(0, FINAL_ROOT)

from archs.models import build_model
from APIs.dataset import WeatherDataset


# ======================================================
# config
# ======================================================
def load_config(path):
    with open(path, "r") as f:
        return json.load(f)


def build_target_denorm_cfg(stats_path):

    with open(stats_path, "r") as f:
        stats = json.load(f)

    target_vars = [
        v
        for v in stats["target_variables"]
        if v["include"]
    ]

    names = []
    cfg = []

    for v in target_vars:

        name = v["name"]

        names.append(name)

        if name.startswith("SoilMoi"):

            p99 = float(v.get("p99", 1.0) or 1.0)

            cfg.append({
                "type": "soil_moisture",
                "p99": max(
                    p99,
                    1e-6
                )
            })

        elif name == "Rainf_f_tavg":

            p99 = max(
                float(v.get("p99", 1.0) or 1.0),
                1e-6
            )

            cfg.append({

                "type": "precip",

                "log1p_p99":
                float(
                    np.log1p(
                        p99
                    )
                )
            })

        elif name == "Qle_tavg":

            cfg.append({

                "type":
                "latent_heat",

                "abs_p99":
                max(
                    float(
                        v.get(
                            "abs_p99",
                            1.0
                        )
                    ),
                    1e-6
                )
            })

        else:

            cfg.append({

                "type":
                "zscore",

                "mean":
                float(
                    v.get(
                        "mean",
                        0
                    )
                ),

                "std":
                max(
                    float(
                        v.get(
                            "std",
                            1
                        )
                    ),
                    1e-6
                )
            })

    return names, cfg


def inverse_normalize(arr, denorm_cfg):

    out = np.empty_like(
        arr,
        dtype=np.float32
    )

    for c, cfg in enumerate(denorm_cfg):

        x = arr[c]

        if cfg["type"] == "soil_moisture":

            out[c] = (
                x
                *
                cfg["p99"]
            )

        elif cfg["type"] == "precip":

            out[c] = np.expm1(
                x
                *
                cfg["log1p_p99"]
            )

        elif cfg["type"] == "latent_heat":

            out[c] = (
                x
                *
                cfg["abs_p99"]
            )

        else:

            out[c] = (
                x
                *
                cfg["std"]
                +
                cfg["mean"]
            )

    return out


# ======================================================
# model
# ======================================================
def load_model(
    config,
    variant,
    checkpoint,
    device
):

    model = build_model(config, variant)

    ckpt = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        ckpt[
            "model_state_dict"
        ]
    )

    model.to(device)
    model.eval()

    return model


# ======================================================
# inference
# ======================================================
@torch.no_grad()
def inference(
    model,
    dataset,
    device,
    output_path,
    channel_names,
    denorm_cfg,
    re_steps,
):
    if re_steps < 1 or re_steps > len(dataset):
        raise ValueError(f"re_steps must be between 1 and {len(dataset)}")

    first_write = True

    stride = 8

    start_indices = np.arange(

        0,

        len(dataset) - re_steps + 1,

        stride,

    )

    for idx in tqdm(start_indices):

        re_var = None

        pred_steps = []
        gt_steps = []

        time_value = idx

        for step in range(re_steps):

            batch = dataset[
                idx + step
            ]

            inputs = (
                batch["input"]
                .unsqueeze(0)
                .to(device)
            )

            targets = (
                batch["target"]
                .unsqueeze(0)
                .to(device)
            )

            mask = (
                batch["mask"]
                .unsqueeze(0)
                .to(device)
            )

            time_code = (
                batch["time_code"]
                .unsqueeze(0)
                .to(device)
            )

            inputs = torch.nan_to_num(inputs)
            targets = torch.nan_to_num(targets)
            mask = torch.nan_to_num(mask)

            if re_var is not None:

                inputs[
                    :,
                    :4
                ] = (
                    re_var[
                        :,
                        :4
                    ]
                    .detach()
                )

            with torch.autocast(
                "cuda",
                enabled=torch.cuda.is_available()
            ):

                outputs = model(
                    inputs,
                    mask=mask,
                    time_code=time_code,
                )

            if isinstance(
                outputs,
                (
                    tuple,
                    list,
                ),
            ):

                outputs = torch.cat(
                    outputs,
                    dim=1,
                )

            re_var = (
                outputs[
                    :,
                    0:4
                ]
                .detach()
            )

            pred = (
                outputs
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )

            gt = (
                targets
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )

            pred_steps.append(
                inverse_normalize(
                    pred,
                    denorm_cfg
                )
            )

            gt_steps.append(
                inverse_normalize(
                    gt,
                    denorm_cfg
                )
            )

            if (
                step == 0
                and
                "time"
                in batch
            ):
                time_value = np.datetime64(
                    f"{batch['year']:04d}-{batch['month']:02d}-{batch['day']:02d}T{batch['time']:02d}:00"
                )

            del (
                inputs,
                targets,
                outputs,
                mask,
            )

        pred_steps = (
            np.stack(
                pred_steps
            )
            .astype(
                np.float32
            )
        )

        gt_steps = (
            np.stack(
                gt_steps
            )
            .astype(
                np.float32
            )
        )

        ds = xr.Dataset(

            {

                "pred_real": (

                    [
                        "time",
                        "step",
                        "channel",
                        "lat",
                        "lon",
                    ],

                    pred_steps[
                        None
                    ],
                ),

                "gt_real": (

                    [
                        "time",
                        "step",
                        "channel",
                        "lat",
                        "lon",
                    ],

                    gt_steps[
                        None
                    ],
                ),

            },

            coords={

                "time":
                [
                    time_value
                ],

                "step":
                np.arange(
                    re_steps
                ),

                "channel":
                channel_names,
            },
        )

        if first_write:

            ds.to_zarr(

                output_path,

                mode="w",

                zarr_version=2,

                consolidated=False,

                encoding={

                    "pred_real": {

                        "dtype": "float32",

                        "_FillValue": None,

                        "chunks": (

                            1,

                            1,

                            len(channel_names),

                            pred_steps.shape[-2],

                            pred_steps.shape[-1],

                        ),

                    },

                    "gt_real": {

                        "dtype": "float32",

                        "_FillValue": None,

                        "chunks": (

                            1,

                            1,

                            len(channel_names),

                            gt_steps.shape[-2],

                            gt_steps.shape[-1],

                        ),

                    },

                },

            )

            first_write = False

        else:

            ds.to_zarr(

                output_path,

                mode="a",

                append_dim="time",

                zarr_version=2,

                consolidated=False,

            )

        del ds
        del pred_steps
        del gt_steps

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nSaved:")
    print(output_path)


# ======================================================
# main
# ======================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)

    parser.add_argument(
        "--data",
        required=True
    )

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--stats",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    parser.add_argument(
        "--re_steps",
        type=int,
        required=True
    )

    args = parser.parse_args()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    config = load_config(
        args.config
    )

    model = load_model(
        config,
        args.model,
        args.checkpoint,
        device
    )

    channel_names, denorm_cfg = (
        build_target_denorm_cfg(
            args.stats
        )
    )

    dataset = WeatherDataset(
        args.data,
        start_time="19000101T000000",
        end_time="21000101T000000",
        stats_json_path=args.stats,
        cache_in_memory=False,
    )

    inference(
        model,
        dataset,
        device,
        args.output,
        channel_names,
        denorm_cfg,
        args.re_steps,
    )
