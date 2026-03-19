# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Evaluate a finetuned MERU model on retrieval tasks using the same protocol
as the LongCLIP evaluation: paired recall@{1, 5, 25, 50} for both Image-to-Text
and Text-to-Image.

Datasets are loaded from JSON files with [{"filename": "...", "caption": "..."}, ...].

Usage:
    python scripts/evaluate_finetune.py \
        --dataset docci \
        --model large \
        --train-config configs/train_meru_vit_l.py \
        --ckpt output/finetune_longclip_large/checkpoint_final.pth \
        --new-context-length 248 \
        --gpus 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

from meru import lorentz as L
from meru.config import LazyConfig, LazyFactory
from meru.longclip import longclip_positional_interpolation
from meru.models import MERU
from meru.tokenizer import Tokenizer


# ---- Argument parser --------------------------------------------------------

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", type=str, default="docci",
    help="Dataset name: docci, coco, flickr30k, DCI, urban, docci+DCI, sharegpt4v, DCI_all")
parser.add_argument("--dataset-json", type=str, default="",
    help="Direct path to a JSON file. Overrides --dataset.")
parser.add_argument("--model", type=str, default="large",
    help="Model size: small (s), base (b), large (l)")
parser.add_argument("--train-config", type=str, default="",
    help="Path to the original training config. Auto-set from --model if empty.")
parser.add_argument("--ckpt", type=str, default="",
    help="Path to finetuned checkpoint (.pth). If empty, evaluates pretrained.")
parser.add_argument("--new-context-length", type=int, default=248,
    help="Extended context length used during finetuning.")
parser.add_argument("--keep-len", type=int, default=20,
    help="Positions kept unchanged in positional interpolation.")
parser.add_argument("--similarity", type=str, default="lorentz",
    choices=["lorentz", "cosine"],
    help="Similarity metric: 'lorentz' (native hyperbolic) or 'cosine'.")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--num-workers", type=int, default=4)
parser.add_argument("--gpus", type=str, default="0",
    help="GPU ID to use (single GPU for evaluation).")
parser.add_argument("--image-size", type=int, default=224)


# ---- Dataset ----------------------------------------------------------------

class JsonRetrievalDataset(Dataset):
    """
    Dataset that loads image-caption pairs from a JSON file.
    Same format as the LongCLIP evaluation:
        [{"filename": "path/to/image.jpg", "caption": "..."}, ...]
    """

    def __init__(self, json_path: str, image_transform=None):
        with open(json_path, "r") as f:
            self.data = json.load(f)
        self.image_transform = image_transform
        logger.info(f"Loaded {len(self.data)} samples from {json_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        image = Image.open(sample["filename"]).convert("RGB")
        if self.image_transform is not None:
            image = self.image_transform(image)
        caption = sample["caption"]
        return image, caption


# ---- Evaluation logic -------------------------------------------------------

@torch.no_grad()
def encode_all(model, dataloader, tokenizer, device, similarity_mode):
    """
    Encode all images and texts from the dataloader.
    """

    all_image_feats = []
    all_text_feats = []

    for images, captions in tqdm(dataloader, desc="Encoding"):
        images = images.to(device)
        tokens = tokenizer(list(captions))

        image_feats = model.encode_image(images, project=True)
        text_feats = model.encode_text(tokens, project=True)

        # If cosine mode, L2-normalize like the attached CLIP eval code.
        if similarity_mode == "cosine":
            image_feats = F.normalize(image_feats, dim=-1)
            text_feats = F.normalize(text_feats, dim=-1)

        all_image_feats.append(image_feats.cpu())
        all_text_feats.append(text_feats.cpu())

    return torch.cat(all_image_feats, dim=0), torch.cat(all_text_feats, dim=0)


@torch.no_grad()
def evaluate(model, dataloader, tokenizer, device, similarity_mode):
    """
    Run the full retrieval evaluation — same logic as the attached CLIP eval:
      1. Encode all images and texts.
      2. Compute (N x N) similarity matrix.
      3. For each query, find rank of the correct match.
      4. Compute recall@{1, 5, 25, 50} for I2T and T2I.
    """

    image_feats, text_feats = encode_all(
        model, dataloader, tokenizer, device, similarity_mode
    )

    # Move to GPU for fast matrix ops.
    image_feats = image_feats.to(device)
    text_feats = text_feats.to(device)

    N = image_feats.shape[0]
    logger.info(f"Computing {N}x{N} similarity matrix ({similarity_mode})...")

    # -- Compute similarity --
    if similarity_mode == "lorentz" and isinstance(model, MERU):
        curv = model.curv.exp()
        similarity = L.pairwise_inner(image_feats, text_feats, curv)
    else:
        # Cosine similarity (features already L2-normalized).
        similarity = torch.mm(image_feats, text_feats.t())

    # -- Image-to-Text (I2T) --
    sorted_indices_i2t = torch.argsort(similarity, descending=True, dim=1)
    correct_indices = torch.arange(N, device=device)
    ranks_i2t = (sorted_indices_i2t == correct_indices[:, None]).nonzero(as_tuple=True)[1]

    # -- Text-to-Image (T2I) --
    sorted_indices_t2i = torch.argsort(similarity.t(), descending=True, dim=1)
    ranks_t2i = (sorted_indices_t2i == correct_indices[:, None]).nonzero(as_tuple=True)[1]

    # -- Recall@K --
    Ks = [1, 5, 25, 50]

    recall_i2t = {K: (ranks_i2t < K).float().mean().item() * 100.0 for K in Ks}
    recall_t2i = {K: (ranks_t2i < K).float().mean().item() * 100.0 for K in Ks}

    return recall_i2t, recall_t2i


# ---- Main -------------------------------------------------------------------

def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    device = (
        torch.device("cuda:0") if torch.cuda.is_available()
        else torch.device("cpu")
    )

    # ----- Resolve model config -----
    model_map = {
        "small": "configs/train_meru_vit_s.py", "s": "configs/train_meru_vit_s.py",
        "base":  "configs/train_meru_vit_b.py", "b": "configs/train_meru_vit_b.py",
        "large": "configs/train_meru_vit_l.py", "l": "configs/train_meru_vit_l.py",
    }
    if not args.train_config:
        if args.model.lower() not in model_map:
            raise ValueError(f"Unknown model '{args.model}'. Choose: small, base, large")
        args.train_config = model_map[args.model.lower()]

    # ----- Resolve dataset JSON -----
    dataset_map = {
        "docci":     "meru/datasets/docci_test.json",
        "coco":      "datasets/coco_test.json",
        "flickr30k": "datasets/flickr30k_test.json",
        "DCI":       "datasets/DCI_test.json",
        "urban":     "datasets/urban_dataset_test.json",
        "docci+DCI": "datasets/docci+DCI_testset.json",
        "sharegpt4v":"datasets/sharegpt4v_test.json",
        "DCI_all":   "datasets/DCI_all_test.json",
    }
    if args.dataset_json:
        json_path = args.dataset_json
    elif args.dataset in dataset_map:
        json_path = dataset_map[args.dataset]
    else:
        raise ValueError(
            f"Unknown dataset '{args.dataset}'. "
            f"Choose: {list(dataset_map.keys())} or use --dataset-json"
        )

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Dataset JSON not found: {json_path}")

    # ----- Build model -----
    logger.info(f"Building model from {args.train_config}...")
    _C_TRAIN = LazyConfig.load(args.train_config)
    model = LazyFactory.build_model(_C_TRAIN, device).eval()

    raw_model = model.module if hasattr(model, "module") else model

    # ----- Apply positional interpolation -----
    old_ctx = raw_model.textual.context_length
    if args.new_context_length > old_ctx:
        logger.info(f"Applying positional interpolation: {old_ctx} -> {args.new_context_length}")
        longclip_positional_interpolation(
            raw_model.textual,
            new_context_length=args.new_context_length,
            keep_len=args.keep_len,
        )
        raw_model.textual.posit_embed = torch.nn.Parameter(
            raw_model.textual.posit_embed.data.to(device)
        )
        raw_model.textual.attn_mask = raw_model.textual.attn_mask.to(device)
        logger.info(f"Context length is now: {raw_model.textual.context_length}")

    # ----- Load finetuned checkpoint -----
    if args.ckpt:
        logger.info(f"Loading checkpoint: {args.ckpt}")
        checkpoint = torch.load(args.ckpt, map_location="cpu")

        # CheckpointManager wraps state_dict under "model" key.
        state_dict = checkpoint.get("model", checkpoint)

        missing, unexpected = raw_model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning(f"Missing keys ({len(missing)}): {missing[:5]}...")
        if unexpected:
            logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
        logger.info("Checkpoint loaded successfully.")
    else:
        logger.info("No checkpoint provided; evaluating with pretrained weights.")

    raw_model.eval()

    # ----- Prepare data -----
    image_transform = T.Compose([
        T.Resize(args.image_size, T.InterpolationMode.BICUBIC),
        T.CenterCrop(args.image_size),
        T.ToTensor(),
    ])

    dataset = JsonRetrievalDataset(json_path, image_transform=image_transform)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=True,
    )

    tokenizer = Tokenizer()

    # ----- Run evaluation -----
    logger.info(f"Evaluating on '{args.dataset}' ({len(dataset)} samples), "
                f"similarity={args.similarity}")

    i2t, t2i = evaluate(raw_model, dataloader, tokenizer, device, args.similarity)

    # ----- Print results (same format as the attached CLIP eval) -----
    print()
    print("=" * 70)
    print(f"  Dataset: {args.dataset}  |  Model: {args.model}  |  "
          f"Similarity: {args.similarity}")
    if args.ckpt:
        print(f"  Checkpoint: {args.ckpt}")
    print("=" * 70)
    print(f"  Text-to-Image: "
          f"{t2i[1]:.2f} & {t2i[5]:.2f} & {t2i[25]:.2f} & {t2i[50]:.2f}")
    print(f"  Image-to-Text: "
          f"{i2t[1]:.2f} & {i2t[5]:.2f} & {i2t[25]:.2f} & {i2t[50]:.2f}")
    print("=" * 70)

    # CSV-friendly output.
    header = "dataset,similarity,T2I_R@1,T2I_R@5,T2I_R@25,T2I_R@50,I2T_R@1,I2T_R@5,I2T_R@25,I2T_R@50"
    values = (f"{args.dataset},{args.similarity},"
              f"{t2i[1]:.2f},{t2i[5]:.2f},{t2i[25]:.2f},{t2i[50]:.2f},"
              f"{i2t[1]:.2f},{i2t[5]:.2f},{i2t[25]:.2f},{i2t[50]:.2f}")
    print(f"\ncopypaste:\n{header}\n{values}")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    args = parser.parse_args()
    main(args)