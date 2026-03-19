# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Finetuning config for MERU ViT-large with LongCLIP-style context extension.
Extends context_length from 77 to 248 tokens using positional interpolation.

Usage:
    python scripts/finetune.py \
        --config configs/finetune_meru_vit_l.py \
        --checkpoint-path checkpoints/meru_vit_l.pth \
        --train-config configs/train_meru_vit_l.py \
        --num-gpus 1 \
        --output-dir ./output/finetune_longclip
"""

from torch.optim import AdamW
from torchvision import transforms as T

from meru.config import LazyCall as L
from meru.data.finetune_dataset import ImageCaptionJsonDataset
from meru.encoders.image_encoders import build_timm_vit
from meru.encoders.text_encoders import TransformerTextEncoder
from meru.models import MERU
from meru.optim import LinearWarmupCosineDecayLR, set_weight_decay_per_param


# ---- LongCLIP positional interpolation settings ----
longclip = dict(
    new_context_length=248,  # Extended from 77. Max with 4x interp = 248.
    keep_len=20,             # Keep first 20 positions unchanged.
)


# ---- Dataset ----
dataset = L(ImageCaptionJsonDataset)(
    json_dir=["../vision-language/GOAL/datasets"],
    image_root="../vision-language/pipline/dataset/images",
    split_prefix="train_",
    image_transform=[
        L(T.RandomResizedCrop)(
            size=224, scale=(0.5, 1.0), interpolation=T.InterpolationMode.BICUBIC
        ),
        L(T.ToTensor)(),
    ],
)


# ---- Model (same architecture as pretrained) ----
model = L(MERU)(
    visual=L(build_timm_vit)(
        arch="vit_large_patch16_224",
        global_pool="token",
        use_sincos2d_pos=True,
    ),
    textual=L(TransformerTextEncoder)(
        arch="L12_W512", vocab_size=49408, context_length=77
    ),
    embed_dim=512,
    curv_init=1.0,
    learn_curv=True,
    entail_weight=0.2,
)


# ---- Optimizer: lower LR for finetuning ----
optim = dict(
    optimizer=L(AdamW)(
        params=L(set_weight_decay_per_param)(
            weight_decay="${..weight_decay}",
            gain_bias_decay=0.0,
            exclude_params=[
                "logit_scale", "visual_alpha", "textual_alpha", "curv"
            ],
        ),
        lr=1e-5,             # Lower LR for finetuning (was 5e-4 for pretraining)
        betas=(0.9, 0.98),
        weight_decay=0.2,
    ),
    lr_scheduler=L(LinearWarmupCosineDecayLR)(
        total_steps="${...train.num_iterations}", warmup_steps=500
    ),
)


# ---- Training schedule ----
train = dict(
    seed=42,
    amp=True,
    total_batch_size=64,     # Smaller batch for finetuning
    num_iterations=10000,    # Adjust based on dataset size
    cudnn_benchmark=True,
    cudnn_deterministic=False,
    num_workers=4,
    ddp=dict(
        broadcast_buffers=False, static_graph=True
    ),
    ddp_fp16_compression=True,
)