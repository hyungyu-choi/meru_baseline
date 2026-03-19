# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
LongCLIP-style positional embedding interpolation for MERU's text encoder.
Extends the context length by interpolating learned positional embeddings.

Reference: LongCLIP (https://arxiv.org/abs/2403.15378)
"""

from __future__ import annotations

import torch
from torch import nn
from loguru import logger


def longclip_positional_interpolation(
    textual: nn.Module,
    new_context_length: int,
    keep_len: int = 20,
):
    """
    Extend the positional embeddings of MERU's TransformerTextEncoder using
    LongCLIP-style interpolation. The first `keep_len` positions are preserved
    as-is, and the remaining positions are interpolated 4x with linear blending.

    This function modifies the text encoder **in-place**.

    Args:
        textual: A `TransformerTextEncoder` instance from MERU.
        new_context_length: Desired new context length (max tokens).
        keep_len: Number of leading positional embeddings to keep unchanged.
            Typically set to 20 to preserve BOS token and early positions.
    """

    pos_embeddings_pre = textual.posit_embed.data  # (old_length, dim)
    old_length, dim = pos_embeddings_pre.shape

    # Compute the maximum possible new length with 4x interpolation.
    max_new_length = 4 * old_length - 3 * keep_len
    if new_context_length > max_new_length:
        raise ValueError(
            f"new_context_length={new_context_length} exceeds the maximum "
            f"achievable length={max_new_length} with 4x interpolation "
            f"(old_length={old_length}, keep_len={keep_len})."
        )

    logger.info(
        f"Extending positional embeddings: {old_length} -> {new_context_length} "
        f"(keep_len={keep_len}, max_possible={max_new_length})"
    )

    pos_embeddings_new = torch.zeros(
        [new_context_length, dim], dtype=pos_embeddings_pre.dtype
    )

    # 1) Copy the first `keep_len` positions unchanged.
    for i in range(keep_len):
        pos_embeddings_new[i] = pos_embeddings_pre[i]

    # 2) Interpolate the middle positions with 4x expansion.
    for i in range(old_length - 1 - keep_len):
        base_idx = 4 * i + keep_len
        src = pos_embeddings_pre[i + keep_len]
        src_next = pos_embeddings_pre[i + 1 + keep_len]

        if base_idx < new_context_length:
            pos_embeddings_new[base_idx] = src
        if base_idx + 1 < new_context_length:
            pos_embeddings_new[base_idx + 1] = 0.75 * src + 0.25 * src_next
        if base_idx + 2 < new_context_length:
            pos_embeddings_new[base_idx + 2] = 0.50 * src + 0.50 * src_next
        if base_idx + 3 < new_context_length:
            pos_embeddings_new[base_idx + 3] = 0.25 * src + 0.75 * src_next

    # 3) Extrapolate the tail positions from the last embedding.
    tail_start = 4 * old_length - 3 * keep_len - 4
    last_emb = pos_embeddings_pre[old_length - 1]
    delta = pos_embeddings_pre[old_length - 1] - pos_embeddings_pre[old_length - 2]

    for j in range(4):
        idx = tail_start + j
        if idx < new_context_length:
            pos_embeddings_new[idx] = last_emb + j * delta / 4.0

    # 4) Update the text encoder in-place.
    textual.posit_embed = nn.Parameter(pos_embeddings_new)
    textual.context_length = new_context_length

    # 5) Regenerate the causal attention mask for the new context length.
    attn_mask = torch.triu(
        torch.full(
            (new_context_length, new_context_length), float("-inf")
        ),
        diagonal=1,
    )
    # Replace the registered buffer.
    textual.attn_mask = attn_mask.bool()

    logger.info(
        f"Positional embeddings extended successfully. "
        f"New posit_embed shape: {textual.posit_embed.shape}, "
        f"New attn_mask shape: {textual.attn_mask.shape}"
    )