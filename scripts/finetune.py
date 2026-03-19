# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Finetune a pretrained MERU or CLIP model with LongCLIP-style positional
embedding interpolation to extend the text encoder's context length.

Usage:
    python scripts/finetune.py \
        --config configs/finetune_meru_vit_l.py \
        --checkpoint-path checkpoints/meru_vit_l.pth \
        --train-config configs/train_meru_vit_l.py \
        --num-gpus 1 \
        --output-dir ./output/finetune_longclip
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

# Ensure the project root is on sys.path so `meru` is importable even without
# `pip install -e .`.  This script lives in <project>/scripts/, so we add the
# parent directory.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import OmegaConf
from torch.cuda import amp
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

import meru.utils.distributed as dist
from meru.config import LazyConfig, LazyFactory
from meru.longclip import longclip_positional_interpolation
from meru.tokenizer import Tokenizer
from meru.utils.checkpointing import CheckpointManager
from meru.utils.timer import Timer


# fmt: off
parser = argparse.ArgumentParser(description=__doc__)

parser.add_argument("--config", required=True,
    help="Path to a finetuning config file (.py).")
parser.add_argument("--checkpoint-path", required=True,
    help="Path to checkpoint of a pretrained MERU/CLIP model.")
parser.add_argument("--train-config", required=True,
    help="Path to the original training config (.py) for the pretrained model.")
parser.add_argument("--json-path", default="",
    help="Path to JSON caption file or directory. Overrides dataset.json_dir in config.")
parser.add_argument("--image-dir", default="",
    help="Path to image directory. Overrides dataset.image_root in config.")
parser.add_argument("--output-dir", default="./output/finetune",
    help="Path to directory to save checkpoints and logs.")
parser.add_argument("--resume", action="store_true",
    help="Resume finetuning from a previous run in --output-dir.")
parser.add_argument("--polar", action="store_true",
    help="Enable polar decomposition losses (height + angular) ON TOP of original MERU losses.")
parser.add_argument("--polar-only", action="store_true",
    help="Use ONLY polar decomposition losses (height + angular). Disables original contrastive and entailment.")
parser.add_argument("--height-weight", type=float, default=0.1,
    help="Weight for height ordering loss (with --polar or --polar-only).")
parser.add_argument("--height-margin", type=float, default=0.05,
    help="Margin for height hinge loss (with --polar or --polar-only).")
parser.add_argument("--angular-weight", type=float, default=0.1,
    help="Weight for angular contrastive loss (with --polar or --polar-only).")
parser.add_argument("--checkpoint-period", type=int, default=2000,
    help="Checkpoint saving period (iterations).")
parser.add_argument("--log-period", type=int, default=50,
    help="Log to stdout/tensorboard periodically.")
parser.add_argument("--num-machines", type=int, default=1)
parser.add_argument("--num-gpus", type=int, default=1)
parser.add_argument("--machine-rank", type=int, default=0)
_random_port = random.randint(2000, 19999)
parser.add_argument("--dist-url", default=f"tcp://127.0.0.1:{_random_port}")
parser.add_argument("overrides", nargs="...", default=[],
    help="Config overrides (key-value pairs).")
# fmt: on


def build_finetune_dataloader(cfg, world_size: int, rank: int):
    """Build DataLoader for a map-style dataset with proper shuffling."""
    dataset = instantiate(cfg.dataset)
    batch_size = cfg.train.total_batch_size // world_size

    sampler = None
    shuffle = True
    if world_size > 1:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.train.num_workers,
        drop_last=True,
        pin_memory=True,
    )


def main(_A: argparse.Namespace):
    # -------------------------------------------------------------------------
    #   BASIC SETUP
    # -------------------------------------------------------------------------
    _C = LazyConfig.load(_A.config)
    _C = LazyConfig.apply_overrides(_C, _A.overrides)

    # Override dataset paths from command line if provided.
    if _A.json_path:
        from omegaconf import ListConfig
        _C.dataset.json_dir = ListConfig([_A.json_path])
        logger.info(f"Overriding dataset.json_dir -> [{_A.json_path}]")
    if _A.image_dir:
        _C.dataset.image_root = _A.image_dir
        logger.info(f"Overriding dataset.image_root -> {_A.image_dir}")

    RANK = dist.get_rank()
    WORLD_SIZE = dist.get_world_size()

    if getattr(_C.train, "seed", None) is None:
        _C.train.seed = int(time.time())

    random.seed(_C.train.seed + RANK)
    np.random.seed(_C.train.seed + RANK)
    torch.manual_seed(_C.train.seed + RANK)
    torch.backends.cudnn.deterministic = _C.train.cudnn_deterministic
    torch.backends.cudnn.benchmark = _C.train.cudnn_benchmark

    output_dir = Path(_A.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    LazyConfig.save(_C, output_dir / "config.yaml")

    logger.add(output_dir / f"log-rank{RANK}.txt", format="{time} {level} {message}")
    logger.info(f"Rank: {RANK}, World size: {WORLD_SIZE}")
    logger.info(OmegaConf.to_yaml(_C))
    logger.info("Command line args:")
    for arg in vars(_A):
        logger.info(f"  {arg:<20}: {getattr(_A, arg)}")

    device = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if _A.num_gpus != 0
        else torch.device("cpu")
    )

    # -------------------------------------------------------------------------
    #   STEP 1: Build model from ORIGINAL training config and load pretrained.
    # -------------------------------------------------------------------------
    _C_TRAIN = LazyConfig.load(_A.train_config)
    logger.info("Building model from original training config...")
    model = LazyFactory.build_model(_C_TRAIN, device)

    # Load pretrained checkpoint.
    logger.info(f"Loading pretrained checkpoint: {_A.checkpoint_path}")
    CheckpointManager(model=model).load(_A.checkpoint_path)
    logger.info("Pretrained weights loaded successfully.")

    # -------------------------------------------------------------------------
    #   STEP 2: Apply LongCLIP positional interpolation.
    # -------------------------------------------------------------------------
    longclip_cfg = _C.get("longclip", None)

    if longclip_cfg is not None:
        new_ctx = longclip_cfg.get("new_context_length", 248)
        keep_len = longclip_cfg.get("keep_len", 20)

        # Access the underlying model (unwrap DDP if needed).
        raw_model = model.module if hasattr(model, "module") else model

        logger.info(
            f"Applying LongCLIP positional interpolation: "
            f"context_length {raw_model.textual.context_length} -> {new_ctx}"
        )
        longclip_positional_interpolation(
            raw_model.textual,
            new_context_length=new_ctx,
            keep_len=keep_len,
        )

        # Move the new parameters/buffers to the correct device.
        raw_model.textual.posit_embed = torch.nn.Parameter(
            raw_model.textual.posit_embed.data.to(device)
        )
        raw_model.textual.attn_mask = raw_model.textual.attn_mask.to(device)

        logger.info(
            f"Text encoder context_length is now: {raw_model.textual.context_length}"
        )
    else:
        logger.info("No longclip config found; skipping positional interpolation.")

    # -------------------------------------------------------------------------
    #   STEP 2.5: Upgrade MERU -> MERUPolar / MERUPolarOnly if requested.
    # -------------------------------------------------------------------------
    if _A.polar_only:
        from meru.models_polar import MERUPolarOnly

        raw_model = model.module if hasattr(model, "module") else model

        logger.info("Upgrading MERU -> MERUPolarOnly (height + angular ONLY).")
        raw_model.__class__ = MERUPolarOnly

        raw_model.height_weight = _A.height_weight
        raw_model.height_margin = _A.height_margin
        raw_model.angular_weight = _A.angular_weight

        logger.info(
            f"  height_weight  = {raw_model.height_weight}\n"
            f"  height_margin  = {raw_model.height_margin}\n"
            f"  angular_weight = {raw_model.angular_weight}\n"
            f"  Original contrastive & entailment: DISABLED"
        )

    elif _A.polar:
        from meru.models_polar import MERUPolar

        raw_model = model.module if hasattr(model, "module") else model

        logger.info("Upgrading MERU -> MERUPolar (original + polar losses).")
        raw_model.__class__ = MERUPolar

        raw_model.height_weight = _A.height_weight
        raw_model.height_margin = _A.height_margin
        raw_model.angular_weight = _A.angular_weight

        logger.info(
            f"  height_weight  = {raw_model.height_weight}\n"
            f"  height_margin  = {raw_model.height_margin}\n"
            f"  angular_weight = {raw_model.angular_weight}"
        )
    else:
        logger.info("Polar loss disabled; using standard MERU losses.")

    # -------------------------------------------------------------------------
    #   STEP 3: Re-wrap model in DDP if multi-GPU (since we modified params).
    # -------------------------------------------------------------------------
    if WORLD_SIZE > 1:
        from torch.nn.parallel import DistributedDataParallel
        from torch.distributed.algorithms.ddp_comm_hooks import default as ddph

        raw_model = model.module if hasattr(model, "module") else model
        model = DistributedDataParallel(
            raw_model, [device], **_C.train.ddp
        )
        if _C.train.amp and _C.train.ddp_fp16_compression:
            model.register_comm_hook(state=None, hook=ddph.fp16_compress_hook)

    # -------------------------------------------------------------------------
    #   STEP 4: Build dataset, optimizer, scheduler.
    # -------------------------------------------------------------------------
    logger.info("Building finetuning dataloader...")
    dataloader = build_finetune_dataloader(_C, WORLD_SIZE, RANK)
    logger.info(f"Dataset size: {len(dataloader.dataset)}, "
                f"Batch size per GPU: {dataloader.batch_size}")

    tokenizer = Tokenizer()

    # Build optimizer and scheduler from finetuning config.
    raw_model = model.module if hasattr(model, "module") else model
    _C.optim.optimizer.params.model = raw_model
    optimizer = instantiate(_C.optim.optimizer)
    scheduler = instantiate(_C.optim.lr_scheduler, optimizer=optimizer)
    scaler = amp.GradScaler(enabled=_C.train.amp)

    # Checkpoint manager for finetuning.
    ckpt_manager = CheckpointManager(
        _A.output_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )
    start_iteration = ckpt_manager.resume() if _A.resume else 0

    # -------------------------------------------------------------------------
    #   STEP 5: Training loop.
    # -------------------------------------------------------------------------
    timer = Timer(start_iteration + 1, total_iterations=_C.train.num_iterations)

    if dist.is_main_process():
        tboard = SummaryWriter(log_dir=_A.output_dir)

    # Create an infinite iterator over the dataloader.
    def infinite_loader(loader):
        epoch = 0
        while True:
            if hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(epoch)
            for batch in loader:
                yield batch
            epoch += 1

    data_iter = infinite_loader(dataloader)

    logger.info(f"Starting finetuning from iteration {start_iteration + 1} "
                f"to {_C.train.num_iterations}...")

    for iteration in range(start_iteration + 1, _C.train.num_iterations + 1):
        data_time = time.perf_counter()
        batch = next(data_iter)
        data_time = time.perf_counter() - data_time

        timer.tic()
        optimizer.zero_grad()

        with amp.autocast(enabled=_C.train.amp):
            tokens = tokenizer(batch["text"])
            output_dict = model(batch["image"].to(device), tokens)
            loss = output_dict["loss"]

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        timer.toc()

        # Logging.
        if iteration % _A.log_period == 0:
            log_str = (
                f"Iter {timer.iteration} | "
                f"Time: {data_time:.3f}s data, {timer.deltas[-1]:.3f}s model | "
                f"ETA: {timer.eta_hhmm} | GPU {dist.gpu_mem_usage()} MB"
            )
            for key, value in output_dict["logging"].items():
                log_str += f" | {key}: {value:.4f}"
            logger.info(log_str)

            if dist.is_main_process():
                tboard.add_scalar("lr", scheduler.get_last_lr()[0], iteration)
                tboard.add_scalar("amp_scale", scaler.get_scale(), iteration)
                for name, _loss in output_dict["logging"].items():
                    tboard.add_scalar(f"finetune/{name}", _loss, iteration)

        # Save checkpoint.
        if iteration % _A.checkpoint_period == 0 and dist.is_main_process():
            ckpt_manager.step(iteration)

    # Save final checkpoint.
    if dist.is_main_process():
        ckpt_manager.final_step()
        logger.info("Finetuning complete. Final checkpoint saved.")


if __name__ == "__main__":
    _A = parser.parse_args()
    if _A.num_gpus == 0:
        main(_A)
    else:
        dist.launch(
            main,
            num_machines=_A.num_machines,
            num_gpus_per_machine=_A.num_gpus,
            machine_rank=_A.machine_rank,
            dist_url=_A.dist_url,
            args=(_A,),
        )