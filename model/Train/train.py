import os
import json
import logging
import argparse
import random
import sys
import time
from inspect import signature

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import GradScaler, autocast


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_ROOT = os.path.dirname(THIS_DIR)
if FINAL_ROOT not in sys.path:
    sys.path.insert(0, FINAL_ROOT)

from archs.models import build_model
from APIs.dataset import WeatherDataset

logger = logging.getLogger(__name__)


# ======================================================
# ======================================================
def set_seed(seed = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_main_process(rank):
    return rank == 0


def init_distributed_mode():
    """
    支持 torchrun 启动的分布式初始化。
    自动绑定 local_rank 到对应 GPU，
    若 PyTorch 版本支持则传 device_id，避免 NCCL 设备未绑定警告。
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        distributed = world_size > 1
    else:
        rank, world_size, local_rank, distributed = 0, 1, 0, False

    if distributed:
        torch.cuda.set_device(local_rank)
        ipg_kwargs = {"backend": "nccl", "init_method": "env://"}
        try:
            if "device_id" in signature(dist.init_process_group).parameters:
                ipg_kwargs["device_id"] = torch.device(f"cuda:{local_rank}")
        except Exception:
            pass

        dist.init_process_group(**ipg_kwargs)
        dist.barrier()

    return distributed, rank, world_size, local_rank


def cleanup_distributed(distributed):
    if distributed and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
        dist.destroy_process_group()


# ======================================================
# ======================================================
def get_warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs, base_lr, min_lr = 1e-6):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        else:
            progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
            cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
            return (min_lr / base_lr) + (1.0 - min_lr / base_lr) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)


# ======================================================
# ======================================================
def masked_mse_loss(outputs, targets, mask):
    criterion = nn.MSELoss(reduction = 'none')
    outputs = torch.nan_to_num(outputs, nan = 0.0, posinf = 0.0, neginf = 0.0)
    targets = torch.nan_to_num(targets, nan = 0.0, posinf = 0.0, neginf = 0.0)
    if mask.dim() == 3:
        mask = mask.unsqueeze(1)
    mask = torch.nan_to_num(mask, nan = 0.0, posinf = 0.0, neginf = 0.0)
    mask = mask.expand(-1, outputs.shape[1], -1, -1)
    loss = criterion(outputs, targets) * mask
    denom = mask.sum(dim = (0, 2, 3)).clamp_min(1.0)   # [C]
    loss_per_ch = loss.sum(dim = (0, 2, 3)) / denom     # [C]
    return loss_per_ch.mean()

def all_ranks_finite(x, device, distributed):
    if not torch.is_tensor(x):
        x = torch.tensor(
            x,
            device=device
        )
    else:
        x = x.detach().to(device)

    finite = torch.isfinite(x).all()

    flag = torch.tensor(
        [1 if finite.item() else 0],
        dtype=torch.int32,
        device=device
    )

    if distributed:
        dist.all_reduce(
            flag,
            op=dist.ReduceOp.MIN
        )

    return flag.item() == 1

# ======================================================
# ======================================================
def load_config(config_path):
    if os.path.isfile(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    raise FileNotFoundError(f"Config not found: {config_path}")


# ======================================================
# ======================================================
def train_model(config, variant, train_data_path, val_data_path, stats_json_path, checkpoint_dir,
                run_name, resume_from_checkpoint = None, resume_reset_optimizer=False,
                distributed = False, rank = 0, world_size = 1, local_rank = 0):
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    if is_main_process(rank):
        logger.info(f"Device: {device} | distributed={distributed} rank={rank} world_size={world_size}")

    set_seed(42)
    torch.backends.cudnn.benchmark = True

    model = build_model(config, variant).to(device)

    if distributed:
        model = DDP(model, device_ids = [local_rank], output_device = local_rank, find_unused_parameters = False)

    train_cfg = config['training']
    batch_size = train_cfg['batch_size']
    num_epochs = train_cfg['num_epochs']
    learning_rate = train_cfg['learning_rate']
    warmup_epochs = train_cfg['warmup_epochs']
    min_lr = train_cfg['min_lr']
    min_delta = train_cfg.get('min_delta', 0.0)
    cache_in_memory = train_cfg.get('cache_in_memory', False)
    pt_mmap = train_cfg.get('pt_mmap', True)

    train_dataset = WeatherDataset(
        train_data_path, '19000101T000000', '21000101T000000',
        stats_json_path, cache_in_memory=cache_in_memory, pt_mmap=pt_mmap
    )
    val_dataset = WeatherDataset(
        val_data_path, '19000101T000000', '21000101T000000',
        stats_json_path, cache_in_memory=cache_in_memory, pt_mmap=pt_mmap
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("Training and validation datasets must contain samples")

    if distributed:
        train_sampler = DistributedSampler(train_dataset, num_replicas = world_size, rank = rank, shuffle = True)
        val_sampler = DistributedSampler(val_dataset, num_replicas = world_size, rank = rank, shuffle = False, drop_last = False)  # 2025-11-13 13:13
        shuffle_flag = False
    else:
        train_sampler, val_sampler, shuffle_flag = None, None, True

    loader_args = dict(
        num_workers = 2,
        prefetch_factor = 2,
        pin_memory = True,
        persistent_workers = True
    )
    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = shuffle_flag, sampler = train_sampler, **loader_args)
    val_loader = DataLoader(val_dataset, batch_size = batch_size, shuffle = False, sampler = val_sampler, **loader_args)

    optimizer = optim.AdamW(model.parameters(), lr = learning_rate, betas = (0.9, 0.95), weight_decay = 5e-5)
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_epochs, num_epochs, learning_rate, min_lr)
    criterion = masked_mse_loss
    scaler = GradScaler(enabled = torch.cuda.is_available())

    train_losses, val_losses = [], []
    start_epoch, best_val_loss = 0, float('inf')

    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        ckpt = torch.load(resume_from_checkpoint, map_location = f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu', weights_only = False)
        (model.module if distributed else model).load_state_dict(ckpt['model_state_dict'])
        if not resume_reset_optimizer:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        else:
            if is_main_process(rank):
                logger.info("Resume model weights only; optimizer/scheduler are reset.")
        start_epoch = ckpt['epoch'] + 1
        train_losses = ckpt.get('train_losses', train_losses)
        val_losses = ckpt.get('val_losses', val_losses)
        best_val_loss = ckpt.get('val_loss', best_val_loss)
        if is_main_process(rank):
            logger.info(f"Resumed from {resume_from_checkpoint} @ epoch {start_epoch}")

    for epoch in range(start_epoch, num_epochs):
        if distributed:
            train_sampler.set_epoch(epoch)

        model.train()
        total_loss, total_samples = 0.0, 0
        skipped_batches = 0
        train_data_time_sum = 0.0
        train_compute_time_sum = 0.0
        train_step_count = 0

        step_end_t = time.perf_counter()
        for batch in train_loader:
            data_ready_t = time.perf_counter()
            train_data_time_sum += data_ready_t - step_end_t
            inputs = torch.nan_to_num(batch['input'].to(device, non_blocking = True), nan = 0.0, posinf = 0.0, neginf = 0.0)
            targets = torch.nan_to_num(batch['target'].to(device, non_blocking = True), nan = 0.0, posinf = 0.0, neginf = 0.0)
            mask = torch.nan_to_num(batch['mask'].to(device, non_blocking = True), nan = 0.0, posinf = 0.0, neginf = 0.0)
            time_codes = batch['time_code'].to(device, non_blocking = True)

            optimizer.zero_grad(set_to_none = True)
            compute_start_t = time.perf_counter()
            with autocast('cuda', enabled = torch.cuda.is_available()):
                outputs = model(inputs, mask = mask, time_code = time_codes)
                if isinstance(outputs, (tuple, list)):
                    outputs = torch.cat(outputs, dim = 1)
                loss = criterion(outputs, targets, mask)

            loss_is_finite = all_ranks_finite(
                loss,
                device,
                distributed
            )

            if not loss_is_finite:
                if is_main_process(rank):
                    logger.warning("Skip non-finite training loss batch on all ranks.")
                    logger.warning(
                        "Batch stats | input[min,max]=[%.4e, %.4e] target[min,max]=[%.4e, %.4e] mask[min,max]=[%.4e, %.4e]",
                        inputs.min().item(), inputs.max().item(),
                        targets.min().item(), targets.max().item(),
                        mask.min().item(), mask.max().item(),
                    )

                skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                step_end_t = time.perf_counter()
                continue

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=train_cfg.get("grad_clip_norm", 1.0)
            )

            grad_is_finite = all_ranks_finite(
                grad_norm,
                device,
                distributed
            )

            if not grad_is_finite:
                if is_main_process(rank):
                    logger.warning("Skip optimizer step because grad_norm is non-finite: %s", grad_norm)

                skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                step_end_t = time.perf_counter()
                continue

            scaler.step(optimizer)
            scaler.update()

            train_compute_time_sum += time.perf_counter() - compute_start_t
            train_step_count += 1

            bs = inputs.size(0)
            total_loss += loss.item() * bs
            total_samples += bs
            step_end_t = time.perf_counter()

        tensor_loss = torch.tensor([total_loss, total_samples], dtype = torch.float64, device = device)
        if distributed:
            dist.all_reduce(tensor_loss, op = dist.ReduceOp.SUM)
        if tensor_loss[1].item() == 0:
            epoch_train_loss = float("nan")
            if is_main_process(rank):
                logger.warning(
                    f"Epoch {epoch + 1}: all training batches were skipped "
                    f"(skipped_batches={skipped_batches})."
                )
        else:
            epoch_train_loss = (tensor_loss[0] / tensor_loss[1]).item()
        train_losses.append(epoch_train_loss)

        model.eval()
        val_total, val_samples = 0.0, 0
        val_data_time_sum = 0.0
        val_compute_time_sum = 0.0
        val_step_count = 0
        with torch.no_grad():
            val_step_end_t = time.perf_counter()
            for batch in val_loader:
                val_data_ready_t = time.perf_counter()
                val_data_time_sum += val_data_ready_t - val_step_end_t
                inputs = torch.nan_to_num(batch['input'].to(device, non_blocking = True), nan = 0.0, posinf = 0.0, neginf = 0.0)
                targets = torch.nan_to_num(batch['target'].to(device, non_blocking = True), nan = 0.0, posinf = 0.0, neginf = 0.0)
                mask = torch.nan_to_num(batch['mask'].to(device, non_blocking = True), nan = 0.0, posinf = 0.0, neginf = 0.0)
                time_codes = batch['time_code'].to(device, non_blocking = True)
                val_compute_start_t = time.perf_counter()
                with autocast('cuda', enabled = torch.cuda.is_available()):
                    outputs = model(inputs, mask = mask, time_code = time_codes)
                    if isinstance(outputs, (tuple, list)):
                        outputs = torch.cat(outputs, dim = 1)
                    loss = criterion(outputs, targets, mask)
                val_compute_time_sum += time.perf_counter() - val_compute_start_t
                val_step_count += 1
                val_total += loss.item() * inputs.size(0)
                val_samples += inputs.size(0)
                val_step_end_t = time.perf_counter()

        tensor_val = torch.tensor([val_total, val_samples], dtype = torch.float64, device = device)
        if distributed:
            dist.all_reduce(tensor_val, op = dist.ReduceOp.SUM)
        epoch_val_loss = (tensor_val[0] / tensor_val[1]).item()
        val_losses.append(epoch_val_loss)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        train_avg_data_t = train_data_time_sum / max(1, train_step_count + skipped_batches)
        train_avg_compute_t = train_compute_time_sum / max(1, train_step_count)
        val_avg_data_t = val_data_time_sum / max(1, val_step_count)
        val_avg_compute_t = val_compute_time_sum / max(1, val_step_count)

        if is_main_process(rank):
            logger.info(f"Epoch [{epoch + 1}/{num_epochs}] Train {epoch_train_loss:.6f} | "
                        f"Val {epoch_val_loss:.6f} | LR {current_lr:.6e} | skipped={skipped_batches} | "
                        f"train(data/compute)={train_avg_data_t:.4f}/{train_avg_compute_t:.4f}s | "
                        f"val(data/compute)={val_avg_data_t:.4f}/{val_avg_compute_t:.4f}s")

        if epoch_val_loss < best_val_loss - min_delta and is_main_process(rank):
            best_val_loss = epoch_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': (model.module if distributed else model).state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': epoch_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
            }, os.path.join(checkpoint_dir, f'checkpoint_sm_{run_name}.pth'))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if is_main_process(rank):
        logger.info("Training completed!")


# ======================================================
# ======================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "Soil moisture PGDL training")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_dir", type = str, required=True)
    parser.add_argument("--TrainData_dir", type = str, required=True)
    parser.add_argument("--ValData_dir", type = str, default = None)
    parser.add_argument("--Task_name", type = str, required=True)
    parser.add_argument("--Config_Vars", type = str, default = None)
    parser.add_argument("--Config_Train", type = str, default = None)
    parser.add_argument("--Resume", type=str, default=None)
    parser.add_argument("--Resume_Reset_Optimizer", action="store_true")

    args = parser.parse_args()

    # ==================== init train dir ====================
    checkpoint_dir = os.path.join(args.base_dir, 'checkpoints');os.makedirs(checkpoint_dir, exist_ok = True)
    Log_dir = os.path.join(args.base_dir, 'Logs');os.makedirs(Log_dir, exist_ok = True)

    # ==================== init DDP ====================
    distributed, rank, world_size, local_rank = init_distributed_mode()

    if is_main_process(rank):
        logging.basicConfig(
            level = logging.INFO,
            format = '%(asctime)s - %(levelname)s - %(message)s',
            handlers = [
                logging.FileHandler(os.path.join(Log_dir, f'Train_{args.Task_name}.log')),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(level = logging.INFO, format = '%(asctime)s - %(levelname)s - %(message)s')

    if is_main_process(rank):
        logger.info(f"Run name: {args.Task_name} | world_size={world_size}")

    val_data_path = args.ValData_dir if args.ValData_dir is not None else args.TrainData_dir
    logger.info(f"Loading training data from {args.TrainData_dir} ...")
    logger.info(f"Loading validation data from {val_data_path} ...")
    stats_json_path = args.Config_Vars or os.path.join(FINAL_ROOT, "Config", "variables.json")
    config_path = args.Config_Train or os.path.join(FINAL_ROOT, "Config", "train.json")
    config = load_config(config_path)

    resume_from_checkpoint = args.Resume

    if resume_from_checkpoint is not None and not os.path.exists(resume_from_checkpoint):
        raise FileNotFoundError(
            f"Resume checkpoint not found: {resume_from_checkpoint}"
        )

    try:
        train_model(
            config = config,
            variant = args.model,
            train_data_path = args.TrainData_dir,
            val_data_path = val_data_path,
            stats_json_path = stats_json_path,
            checkpoint_dir = checkpoint_dir,
            run_name = args.Task_name,
            resume_from_checkpoint = resume_from_checkpoint,
            resume_reset_optimizer = args.Resume_Reset_Optimizer,
            distributed = distributed,
            rank = rank,
            world_size = world_size,
            local_rank = local_rank
        )
    finally:
        cleanup_distributed(distributed)
