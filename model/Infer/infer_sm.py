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
# load config
# ======================================================
def load_config(path):
    with open(path, "r") as f:
        return json.load(f)

def build_target_denorm_cfg(stats_path):
    with open(stats_path, "r") as f:
        stats = json.load(f)
    target_vars = [v for v in stats["target_variables"] if v["include"]]
    cfg = []
    names = []
    for v in target_vars:
        name = v["name"]
        names.append(name)
        if name.startswith("SoilMoi"):
            p99 = float(v.get("p99", 1.0) or 1.0)
            if p99 == 0:
                p99 = 1.0
            cfg.append({"type": "soil_moisture", "p99": p99})
        elif name == "Rainf_f_tavg":
            p99 = float(v.get("p99", 1.0) or 1.0)
            if p99 <= 0:
                p99 = 1.0
            log1p_p99 = np.log1p(p99)
            if log1p_p99 == 0:
                log1p_p99 = 1.0
            cfg.append({"type": "precip", "log1p_p99": float(log1p_p99)})
        elif name == "Qle_tavg":
            abs_p99 = float(v.get("abs_p99", 1.0) or 1.0)
            if abs_p99 == 0:
                abs_p99 = 1.0
            cfg.append({"type": "latent_heat", "abs_p99": abs_p99})
        else:
            mean = float(v.get("mean", 0.0) or 0.0)
            std = float(v.get("std", 1.0) or 1.0)
            if std == 0:
                std = 1.0
            cfg.append({"type": "zscore", "mean": mean, "std": std})
    return names, cfg

def inverse_normalize(arr, denorm_cfg):
    # arr: [C, H, W]
    out = np.empty_like(arr, dtype=np.float32)
    for c, cfg in enumerate(denorm_cfg):
        x = arr[c]
        t = cfg["type"]
        if t == "soil_moisture":
            out[c] = x * cfg["p99"]
        elif t == "precip":
            out[c] = np.expm1(x * cfg["log1p_p99"])
        elif t == "latent_heat":
            out[c] = x * cfg["abs_p99"]
        else:
            out[c] = x * cfg["std"] + cfg["mean"]
    return out


# ======================================================
# build model
# ======================================================
def load_model(config, variant, checkpoint, device):

    model = build_model(config, variant)

    ckpt = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        ckpt["model_state_dict"]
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
):

    preds = []
    gts = []
    preds_real = []
    gts_real = []
    masks = []
    times = []

    for idx in tqdm(range(len(dataset))):

        batch = dataset[idx]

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

        with torch.autocast(
            "cuda",
            enabled=torch.cuda.is_available()
        ):

            outputs = model(
                inputs,
                mask=mask,
                time_code=time_code
            )

            if isinstance(outputs, (tuple, list)):
                outputs = torch.cat(
                    outputs,
                    dim=1
                )

        pred = (
            outputs
            .squeeze(0)
            .cpu()
            .float()
            .numpy()
        )

        gt = (
            targets
            .squeeze(0)
            .cpu()
            .float()
            .numpy()
        )

        m = (
            mask
            .squeeze(0)
            .cpu()
            .float()
            .numpy()
        )

        preds.append(pred)
        gts.append(gt)
        preds_real.append(inverse_normalize(pred, denorm_cfg))
        gts_real.append(inverse_normalize(gt, denorm_cfg))
        masks.append(m)

        times.append(np.datetime64(
            f"{batch['year']:04d}-{batch['month']:02d}-{batch['day']:02d}T{batch['time']:02d}:00"
        ))

    preds = np.stack(preds)
    gts = np.stack(gts)
    preds_real = np.stack(preds_real)
    gts_real = np.stack(gts_real)
    masks = np.stack(masks)

    print("Prediction:", preds.shape)
    print("GT:", gts.shape)

    data_vars = {

        "pred_real": (
            ["time", "channel", "lat", "lon"],
            preds_real
        ),
        "gt_real": (
            ["time", "channel", "lat", "lon"],
            gts_real
        )
    }

    coords = {}

    if len(times) > 0:
        coords["time"] = np.array(times)
    coords["channel"] = np.array(channel_names, dtype=object)

    ds = xr.Dataset(
        data_vars=data_vars,
        coords=coords
    )

    encoding = {

        "pred_real": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        },
        "gt_real": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        }
    }

    ds.to_netcdf(
        output_path,
        encoding=encoding
    )

    print(f"\nSaved:")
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
    channel_names, denorm_cfg = build_target_denorm_cfg(args.stats)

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
    )
