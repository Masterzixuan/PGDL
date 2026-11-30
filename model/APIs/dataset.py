import json
import warnings
import numpy as np
from torch.utils.data import Dataset
from datetime import datetime
import torch
import xarray as xr

class WeatherDataset(Dataset):
    def __init__(self, input_dir, start_time, end_time, stats_json_path, cache_in_memory=False, pt_mmap=True):
        """
        自定义数据集，用于加载 Input_data 和 Target_data 文件对，根据 JSON 文件选择变量并进行归一化。

        Args:
            input_dir (str): Input_data 文件夹路径
            target_dir (str): Target_data 文件夹路径
            start_time (str): 起始时间，格式为 'YYYYMMDDTHHMMSS'（如 '20150401T000000'）
            end_time (str): 终止时间，格式为 'YYYYMMDDTHHMMSS'（如 '20150430T235959'）
            stats_json_path (str): 包含变量名、mean、std 和 include 的 JSON 文件路径
            transform (callable, optional): 额外的变换
        """
        self.input_dir = input_dir
        self.cache_in_memory = cache_in_memory
        self.pt_mmap = pt_mmap
        self.cached = None
        self.ds = None

        # 加载 JSON 文件中的变量名、均值、标准差和 include 字段
        with open(stats_json_path, 'r') as f:
            stats = json.load(f)

        # 提取选中的变量（include: true）
        self.input_vars = [var for var in stats['input_variables'] if var['include']]
        self.target_vars = [var for var in stats['target_variables'] if var['include']]

        # 验证选中的变量数量（可选，根据你的需求）
        if len(self.input_vars) == 0 or len(self.target_vars) == 0:
            raise ValueError("至少需要选择一个输入变量和一个输出变量")

        # 保存变量名和索引（用于调试或验证）
        self.input_var_names = [var['name'] for var in self.input_vars]
        self.target_var_names = [var['name'] for var in self.target_vars]
        self.input_indices = [i for i, var in enumerate(stats['input_variables']) if var['include']]
        self.target_indices = [i for i, var in enumerate(stats['target_variables']) if var['include']]

        # 每个变量的归一化配置（按要求中的物理约束执行）
        self.input_norm_cfg = [self._build_norm_config(var) for var in self.input_vars]
        self.target_norm_cfg = [self._build_norm_config(var) for var in self.target_vars]

        # 将时间字符串转换为 datetime 对象
        self.start_time = datetime.strptime(start_time, '%Y%m%dT%H%M%S')
        self.end_time = datetime.strptime(end_time, '%Y%m%dT%H%M%S')

        if str(self.input_dir).endswith(".pt"):
            self._load_pt_pack()
        else:
            self.ds = self._lazy_load()
            self.input_indices = self._resolve_var_indices(
                data_array=self.ds["input"],
                selected_var_names=self.input_var_names,
                full_stats_vars=stats["input_variables"],
                default_indices=self.input_indices,
                array_name="input",
            )
            self.target_indices = self._resolve_var_indices(
                data_array=self.ds["target"],
                selected_var_names=self.target_var_names,
                full_stats_vars=stats["target_variables"],
                default_indices=self.target_indices,
                array_name="target",
            )
            if self.cache_in_memory:
                self._build_cache()

    def _lazy_load(self):
        df = xr.open_dataset(self.input_dir)
        df = df.sel(time = slice(self.start_time, self.end_time))
        return df
    def _load_netcdf(self):

        df = xr.open_dataset(self.input_dir)
        df = df.sel(time = slice(self.start_time, self.end_time))
        input = df['input'].values  # 形状 [time, V_input, H, W]
        target = df['target'].values
        time = df['time'].values  # 形状 [time]
        year = [t.astype('datetime64[ms]').astype(np.datetime64).item().year for t in time]
        month = [t.astype('datetime64[ms]').astype(np.datetime64).item().month for t in time]
        day = [t.astype('datetime64[ms]').astype(np.datetime64).item().day for t in time]
        hour = [t.astype('datetime64[ms]').astype(np.datetime64).item().hour for t in time]

        input = torch.from_numpy(input).float()  # 转换为 PyTorch 张量
        target = torch.from_numpy(target).float()

        input = input[:, self.input_indices, :, :]  # 选择指定的输入变量
        target = target[:, self.target_indices, :, :]

        return input, target, year, month, day, hour

    def _build_cache(self):
        input_np = self.ds["input"].values[:, self.input_indices, :, :].astype(np.float32, copy=False)
        target_np = self.ds["target"].values[:, self.target_indices, :, :].astype(np.float32, copy=False)
        if "mask" not in self.ds:
            raise KeyError("nc 文件中缺少变量 'mask'")
        if "time" in self.ds["mask"].dims:
            mask_np = self.ds["mask"].values.astype(np.float32, copy=False)   # [T,H,W]
        else:
            m = self.ds["mask"].values.astype(np.float32, copy=False)         # [H,W]
            mask_np = np.broadcast_to(m[None, ...], (input_np.shape[0],) + m.shape).copy()
        time_np = self.ds["time"].values
        self.cached = {
            "input": torch.from_numpy(input_np),
            "target": torch.from_numpy(target_np),
            "mask": torch.from_numpy(mask_np),
            "time": time_np,
        }

    @staticmethod
    def _as_float32_tensor(value):
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        if value.dtype == torch.float32:
            return value
        return value.float()

    def _load_pt_pack(self):
        load_kwargs = {"map_location": "cpu", "weights_only": False}
        if self.pt_mmap:
            load_kwargs["mmap"] = True
        try:
            pack = torch.load(self.input_dir, **load_kwargs)
        except (TypeError, ValueError, RuntimeError) as exc:
            if not self.pt_mmap:
                raise
            warnings.warn(
                f"torch.load(..., mmap=True) 不可用，已回退到普通加载；CPU 内存可能随 DDP 进程数放大。原因: {exc}",
                RuntimeWarning,
            )
            load_kwargs.pop("mmap", None)
            pack = torch.load(self.input_dir, **load_kwargs)
        required = ["input", "target", "mask"]
        for key in required:
            if key not in pack:
                raise KeyError(f"pt 文件缺少关键字段: {key}")

        target = self._as_float32_tensor(pack["target"])
        src_target_names = pack.get("target_var_names", None)

        # Reorder target channels to match config target order.
        # Desired order is self.target_var_names.
        if src_target_names is not None:
            src_target_names = [str(n) for n in src_target_names]
            if all(n in src_target_names for n in self.target_var_names):
                reorder = [src_target_names.index(n) for n in self.target_var_names]
                target = target[:, reorder, :, :]
        else:
            # Fallback for old pt packs with known raw order: [LE, SH, SM1, SM2, SM3]
            known_src = [
                "Qle_tavg",
                "Qh_tavg",
                "SoilMoi0_10cm_inst",
                "SoilMoi10_40cm_inst",
                "SoilMoi40_100cm_inst",
            ]
            if target.shape[1] == 5 and all(n in known_src for n in self.target_var_names):
                reorder = [known_src.index(n) for n in self.target_var_names]
                target = target[:, reorder, :, :]

        self.cached = {
            "input": self._as_float32_tensor(pack["input"]),
            "target": target,
            "mask": self._as_float32_tensor(pack["mask"]),
        }
        # 优先读取已打包时间字段
        self.cached["year"] = pack.get("year", None)
        self.cached["month"] = pack.get("month", None)
        self.cached["day"] = pack.get("day", None)
        self.cached["hour"] = pack.get("hour", None)
        self.cached["time"] = pack.get("time", None)

    @staticmethod
    def _get_channel_dim_name(data_array):
        # channel 维通常是除 time/lat/lon 外的那一维
        excluded = {"time", "lat", "latitude", "lon", "longitude", "x", "y"}
        for d in data_array.dims:
            if d.lower() not in excluded:
                return d
        # 兜底：time 后第一维
        if len(data_array.dims) >= 2:
            return data_array.dims[1]
        raise ValueError(f"无法从变量 {data_array.name} 解析通道维，dims={data_array.dims}")

    def _resolve_var_indices(self, data_array, selected_var_names, full_stats_vars, default_indices, array_name):
        """
        解析通道索引优先级：
        1) 通道坐标可用时按变量名匹配（最稳妥）
        2) 通道数 == 完整 stats 变量数 -> 用 include 的原始索引
        3) 通道数 == 已选变量数 -> 假设 nc 已预筛选，按顺序 0..N-1
        """
        ch_dim = self._get_channel_dim_name(data_array)
        ch_size = int(data_array.sizes[ch_dim])

        # 1) 按坐标名匹配
        if ch_dim in data_array.coords:
            coord_vals = [str(v) for v in data_array.coords[ch_dim].values.tolist()]
            if all(name in coord_vals for name in selected_var_names):
                return [coord_vals.index(name) for name in selected_var_names]

        # 2) 按完整变量表索引
        if ch_size == len(full_stats_vars):
            if max(default_indices) >= ch_size:
                raise IndexError(
                    f"{array_name} 通道数={ch_size}，但 include 索引最大值={max(default_indices)}，索引越界。"
                )
            return default_indices

        # 3) 按已选变量数顺序
        if ch_size == len(selected_var_names):
            return list(range(ch_size))

        raise ValueError(
            f"无法解析 {array_name} 通道映射：通道数={ch_size}，"
            f"已选变量数={len(selected_var_names)}，完整变量数={len(full_stats_vars)}。"
            f"请在 nc 中提供可匹配的通道坐标名称。"
        )

    @staticmethod
    def _safe_value(value, default):
        if value is None:
            return default
        v = float(value)
        if np.isnan(v) or np.isinf(v):
            return default
        return v

    def _build_norm_config(self, var):
        """
        根据变量名构建归一化配置：
        1) SoilMoi*      -> x / p99
        2) Rainf_f_tavg  -> log1p(x) / log1p(p99)
        3) Qle_tavg      -> x / abs_p99
        4) 其他变量       -> (x - mean) / std
        """
        name = var["name"]

        if name.startswith("SoilMoi"):
            p99 = self._safe_value(var.get("p99"), 1.0)
            if p99 == 0:
                p99 = 1.0
            return {"type": "soil_moisture", "p99": p99}

        if name == "Rainf_f_tavg":
            p99 = self._safe_value(var.get("p99"), 1.0)
            if p99 <= 0:
                p99 = 1.0
            log1p_p99 = np.log1p(p99)
            if log1p_p99 == 0:
                log1p_p99 = 1.0
            return {"type": "precip", "log1p_p99": log1p_p99}

        if name == "Qle_tavg":
            abs_p99 = self._safe_value(var.get("abs_p99"), 1.0)
            if abs_p99 == 0:
                abs_p99 = 1.0
            return {"type": "latent_heat", "abs_p99": abs_p99}

        mean = self._safe_value(var.get("mean"), 0.0)
        std = self._safe_value(var.get("std"), 1.0)
        if std == 0:
            std = 1.0
        return {"type": "zscore", "mean": mean, "std": std}

    def _normalize_by_config(self, data, norm_cfg):
        # data: torch.Tensor, shape [C, H, W]
        out = torch.empty_like(data)
        for c, cfg in enumerate(norm_cfg):
            x = data[c]
            norm_type = cfg["type"]
            if norm_type == "soil_moisture":
                out[c] = x / cfg["p99"]
            elif norm_type == "precip":
                # 保证降水非负，避免 log1p 进入非法区间
                out[c] = torch.log1p(torch.clamp_min(x, 0.0)) / cfg["log1p_p99"]
            elif norm_type == "latent_heat":
                out[c] = x / cfg["abs_p99"]
            else:
                out[c] = (x - cfg["mean"]) / cfg["std"]
        return out


    def __len__(self):
        if self.cached is not None:
            return int(self.cached["input"].shape[0])
        return self.ds.time.shape[0]
    def __getitem__(self, idx):
        """
        获取索引为 idx 的数据对，选择指定变量并进行归一化。
        """
        if self.cached is not None:
            input_data = self.cached["input"][idx]
            target_data = self.cached["target"][idx]
            mask_data = self.cached["mask"][idx]
            if self.cached.get("month", None) is not None:
                year = int(self.cached["year"][idx]) if self.cached.get("year", None) is not None else 2000
                month = int(self.cached["month"][idx])
                day = int(self.cached["day"][idx]) if self.cached.get("day", None) is not None else 1
                hour = int(self.cached["hour"][idx]) if self.cached.get("hour", None) is not None else 0
            else:
                t = self.cached["time"][idx].astype('datetime64[ms]').astype(np.datetime64).item()
                year = t.year
                month = t.month
                day = t.day
                hour = t.hour
        else:
            input_data = self.ds['input'].isel(time=idx).values[self.input_indices]
            target_data = self.ds['target'].isel(time=idx).values[self.target_indices]
            if 'mask' not in self.ds:
                raise KeyError("nc 文件中缺少变量 'mask'")
            if 'time' in self.ds['mask'].dims:
                mask_data = self.ds['mask'].isel(time=idx).values
            else:
                mask_data = self.ds['mask'].values
            t = self.ds['time'].values[idx].astype('datetime64[ms]').astype(np.datetime64).item()
            year = t.year
            month = t.month
            day = t.day
            hour = t.hour

        # 时间编码 sin/cos 加入月时间编码
        angle = 2 * np.pi * month / 12.
        time_code = np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)  # shape=(2,)

        # ---- 转为 Tensor ----
        if not torch.is_tensor(input_data):
            input_data = torch.from_numpy(input_data).float()
            target_data = torch.from_numpy(target_data).float()
            mask_data = torch.from_numpy(mask_data).float()
        else:
            input_data = input_data.float()
            target_data = target_data.float()
            mask_data = mask_data.float()
        time_code = torch.from_numpy(time_code).float()

        # ---- 归一化 ----
        input_data = self._normalize_by_config(input_data, self.input_norm_cfg)
        target_data = self._normalize_by_config(target_data, self.target_norm_cfg)

        return {
            'input': input_data,         # [C, H, W]
            'target': target_data,       # [C_out, H, W]
            'mask': mask_data,           # [H, W]
            'time_code': time_code,      # [2]   ★★★ 新增的季节编码
            'year': year,
            'month': month,
            'day': day,
            'time': hour
        }
