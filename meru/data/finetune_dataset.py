# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Dataset for finetuning MERU/CLIP models on custom image-caption pairs stored
as JSON files. Each JSON is a list of dicts with "filename" and "caption" keys.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Callable

from loguru import logger
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


class ImageCaptionJsonDataset(Dataset):
    """
    A map-style dataset that loads image-caption pairs from one or more JSON files.
    Each JSON file is a list of dicts: [{"filename": "...", "caption": "..."}, ...].

    Images whose filenames do not start with the specified `split_prefix`
    (e.g. "train_") are automatically filtered out.
    """

    def __init__(
        self,
        json_dir: str | list[str],
        image_root: str = "",
        split_prefix: str = "train_",
        image_transform: list[Callable] | None = None,
    ):
        """
        Args:
            json_dir: Path (or glob pattern) to directory containing JSON files,
                or a list of JSON file paths.
            image_root: Root directory to resolve relative image paths. If empty,
                paths in JSON are used as-is (possibly relative to CWD).
            split_prefix: Only include samples whose image filename (basename)
                starts with this prefix. Set to "" to include all.
            image_transform: List of torchvision transforms for images.
        """
        super().__init__()

        self.image_root = image_root
        self.split_prefix = split_prefix

        if image_transform is None:
            image_transform = [T.Resize(224), T.CenterCrop(224), T.ToTensor()]
        self.image_transform = T.Compose(image_transform)

        # Collect all JSON files.
        if isinstance(json_dir, str):
            json_dir = [json_dir]

        json_files = []
        for pattern in json_dir:
            if os.path.isdir(pattern):
                json_files.extend(sorted(glob.glob(os.path.join(pattern, "*.json"))))
            elif "*" in pattern:
                json_files.extend(sorted(glob.glob(pattern)))
            else:
                json_files.append(pattern)

        # Load all samples from JSON files.
        self.samples: list[dict] = []
        for jf in json_files:
            with open(jf, "r") as f:
                data = json.load(f)

            # Handle both list-of-dicts and dict-of-lists formats.
            if isinstance(data, dict):
                # Could be a single sample or a nested structure.
                # Check if it looks like a single sample (has string values).
                if all(isinstance(v, str) for v in data.values()):
                    data = [data]
                else:
                    logger.warning(
                        f"Skipping {jf}: dict with non-string values. "
                        f"Keys: {list(data.keys())}"
                    )
                    continue

            if isinstance(data, list) and len(data) > 0:
                # Log the keys of the first sample for debugging.
                logger.info(
                    f"Loaded {jf}: {len(data)} entries, "
                    f"keys in first entry: {list(data[0].keys())}"
                )
                self.samples.extend(data)
            else:
                logger.warning(f"Skipping {jf}: empty or unexpected format.")

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No samples loaded from {json_files}. Check file paths and format."
            )

        # Auto-detect the filename key: try common variants.
        first = self.samples[0]
        _filename_key = None
        for candidate in ["filename", "file_name", "image", "image_path", "img", "path", "file"]:
            if candidate in first:
                _filename_key = candidate
                break
        if _filename_key is None:
            raise KeyError(
                f"Cannot find a filename key in JSON entries. "
                f"Available keys: {list(first.keys())}. "
                f"Expected one of: filename, file_name, image, image_path, img, path, file"
            )

        _caption_key = None
        for candidate in ["caption", "text", "captions", "description", "label"]:
            if candidate in first:
                _caption_key = candidate
                break
        if _caption_key is None:
            raise KeyError(
                f"Cannot find a caption key in JSON entries. "
                f"Available keys: {list(first.keys())}. "
                f"Expected one of: caption, text, captions, description, label"
            )

        self._filename_key = _filename_key
        self._caption_key = _caption_key
        logger.info(f"Using JSON keys: filename='{_filename_key}', caption='{_caption_key}'")

        # Filter by split prefix.
        if split_prefix:
            before = len(self.samples)
            self.samples = [
                s for s in self.samples
                if os.path.basename(s[self._filename_key]).startswith(split_prefix)
            ]
            logger.info(
                f"Filtered {before} -> {len(self.samples)} samples "
                f"with prefix '{split_prefix}'"
            )

        logger.info(
            f"ImageCaptionJsonDataset: {len(self.samples)} samples from "
            f"{len(json_files)} JSON file(s)."
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        image_path = sample[self._filename_key]

        # Resolve relative paths: JSON paths may be relative to json_dir.
        if self.image_root:
            image_path = os.path.join(self.image_root, os.path.basename(image_path))

        image = Image.open(image_path).convert("RGB")
        image = self.image_transform(image)

        return {
            "__key__": os.path.splitext(os.path.basename(sample[self._filename_key]))[0],
            "image": image,
            "text": sample[self._caption_key],
        }