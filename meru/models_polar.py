# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
MERU model extended with polar decomposition losses.

After lifting embeddings onto the Lorentz hyperboloid via exp_map, we decompose
the space components h into:
    r = ||h||          (radial / height component, scalar)
    a = h / ||h||      (angular / direction component, unit vector)

Two additional losses are introduced:

1. **Height loss**: Enforces the partial-order hierarchy in hyperbolic space.
   Since text entails (is more general than) its paired image, text should be
   closer to the origin: r_text < r_image. Implemented as a hinge loss:
       L_height = mean(max(0, r_text - r_image + margin))

2. **Angular contrastive loss**: Applies a CLIP-style cross-entropy contrastive
   loss on the angular components a, using cosine similarity.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

import meru.utils.distributed as dist
from meru import lorentz as L
from meru.models import MERU


class MERUPolar(MERU):
    """
    MERU with additional polar decomposition losses on the space components
    of hyperbolic embeddings.
    """

    def __init__(
        self,
        visual: nn.Module,
        textual: nn.Module,
        embed_dim: int,
        curv_init: float = 1.0,
        learn_curv: bool = True,
        entail_weight: float = 0.2,
        height_weight: float = 0.1,
        height_margin: float = 0.05,
        angular_weight: float = 0.1,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        """
        Additional args beyond MERU:

        Args:
            height_weight: Weight for the height (radial ordering) loss.
            height_margin: Margin for the hinge loss on radial components.
                L_height = max(0, r_text - r_image + margin).
            angular_weight: Weight for the angular contrastive loss.
        """
        super().__init__(
            visual=visual,
            textual=textual,
            embed_dim=embed_dim,
            curv_init=curv_init,
            learn_curv=learn_curv,
            entail_weight=entail_weight,
            pixel_mean=pixel_mean,
            pixel_std=pixel_std,
        )
        self.height_weight = height_weight
        self.height_margin = height_margin
        self.angular_weight = angular_weight

    def forward(
        self, images: torch.Tensor, tokens: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass with original MERU losses + polar decomposition losses.
        """

        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # shape: (batch_size, embed_dim) — space components on the hyperboloid.
        image_feats = self.encode_image(images, project=True)
        text_feats = self.encode_text(tokens, project=True)

        # Gather across GPUs for contrastive loss.
        all_image_feats = dist.gather_across_processes(image_feats)
        all_text_feats = dist.gather_across_processes(text_feats)
        all_image_feats = torch.cat(all_image_feats, dim=0)
        all_text_feats = torch.cat(all_text_feats, dim=0)

        with torch.autocast(self.device.type, dtype=torch.float32):
            # ==================================================================
            # 1) Original MERU contrastive loss (on hyperbolic distances).
            # ==================================================================
            image_logits = -L.pairwise_dist(image_feats, all_text_feats, _curv)
            text_logits = -L.pairwise_dist(text_feats, all_image_feats, _curv)

            batch_size = image_feats.shape[0]
            targets = torch.arange(batch_size, device=image_logits.device)
            targets = targets + batch_size * self._rank

            self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)
            _scale = self.logit_scale.exp()

            contrastive_loss = 0.5 * (
                F.cross_entropy(_scale * image_logits, targets)
                + F.cross_entropy(_scale * text_logits, targets)
            )

            # ==================================================================
            # 2) Original MERU entailment loss (cone aperture).
            # ==================================================================
            _angle = L.oxy_angle(text_feats, image_feats, _curv)
            _aperture = L.half_aperture(text_feats, _curv)
            entailment_loss = torch.clamp(_angle - _aperture, min=0).mean()

            # ==================================================================
            # 3) Polar decomposition: r = ||h||, a = h / ||h||
            # ==================================================================
            eps = 1e-8

            r_image = torch.norm(image_feats, dim=-1)  # (B,)
            r_text = torch.norm(text_feats, dim=-1)     # (B,)

            a_image = image_feats / (r_image.unsqueeze(-1) + eps)  # (B, D)
            a_text = text_feats / (r_text.unsqueeze(-1) + eps)     # (B, D)

            # ==================================================================
            # 4) Height loss: r_text should be < r_image for matched pairs.
            #    Hinge loss: max(0, r_text - r_image + margin)
            # ==================================================================
            height_loss = torch.clamp(
                r_text - r_image + self.height_margin, min=0
            ).mean()

            # ==================================================================
            # 5) Angular contrastive loss: cosine similarity on unit vectors.
            # ==================================================================
            # Gather angular components across GPUs.
            all_a_image = dist.gather_across_processes(a_image)
            all_a_text = dist.gather_across_processes(a_text)
            all_a_image = torch.cat(all_a_image, dim=0)
            all_a_text = torch.cat(all_a_text, dim=0)

            # Cosine similarity (a is already unit-normalized).
            angular_image_logits = _scale * (a_image @ all_a_text.T)
            angular_text_logits = _scale * (a_text @ all_a_image.T)

            angular_loss = 0.5 * (
                F.cross_entropy(angular_image_logits, targets)
                + F.cross_entropy(angular_text_logits, targets)
            )

            # ==================================================================
            # Total loss
            # ==================================================================
            loss = contrastive_loss

            if self.entail_weight > 0:
                loss = loss + self.entail_weight * entailment_loss

            if self.height_weight > 0:
                loss = loss + self.height_weight * height_loss

            if self.angular_weight > 0:
                loss = loss + self.angular_weight * angular_loss

        return {
            "loss": loss,
            "logging": {
                "contrastive_loss": contrastive_loss,
                "entailment_loss": entailment_loss,
                "height_loss": height_loss,
                "angular_loss": angular_loss,
                "logit_scale": _scale,
                "curv": _curv,
                "r_image_mean": r_image.mean(),
                "r_text_mean": r_text.mean(),
            },
        }


class MERUPolarOnly(MERU):
    """
    MERU variant that uses ONLY polar decomposition losses.
    The original hyperbolic contrastive loss and entailment loss are disabled.

    Total loss = height_weight * height_loss + angular_weight * angular_loss
    """

    def __init__(
        self,
        visual: nn.Module,
        textual: nn.Module,
        embed_dim: int,
        curv_init: float = 1.0,
        learn_curv: bool = True,
        entail_weight: float = 0.0,
        height_weight: float = 0.1,
        height_margin: float = 0.05,
        angular_weight: float = 0.1,
        pixel_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        pixel_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        super().__init__(
            visual=visual,
            textual=textual,
            embed_dim=embed_dim,
            curv_init=curv_init,
            learn_curv=learn_curv,
            entail_weight=entail_weight,
            pixel_mean=pixel_mean,
            pixel_std=pixel_std,
        )
        self.height_weight = height_weight
        self.height_margin = height_margin
        self.angular_weight = angular_weight

    def forward(
        self, images: torch.Tensor, tokens: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass with ONLY height loss + angular contrastive loss.
        No original hyperbolic contrastive or entailment loss.
        """

        self.curv.data = torch.clamp(self.curv.data, **self._curv_minmax)
        _curv = self.curv.exp()

        self.visual_alpha.data = torch.clamp(self.visual_alpha.data, max=0.0)
        self.textual_alpha.data = torch.clamp(self.textual_alpha.data, max=0.0)

        # shape: (batch_size, embed_dim) — space components on the hyperboloid.
        image_feats = self.encode_image(images, project=True)
        text_feats = self.encode_text(tokens, project=True)

        with torch.autocast(self.device.type, dtype=torch.float32):
            # ==================================================================
            # Polar decomposition: r = ||h||, a = h / ||h||
            # ==================================================================
            eps = 1e-8

            r_image = torch.norm(image_feats, dim=-1)   # (B,)
            r_text = torch.norm(text_feats, dim=-1)      # (B,)

            a_image = image_feats / (r_image.unsqueeze(-1) + eps)  # (B, D)
            a_text = text_feats / (r_text.unsqueeze(-1) + eps)     # (B, D)

            # ==================================================================
            # Height loss: r_text should be < r_image for matched pairs.
            # ==================================================================
            height_loss = torch.clamp(
                r_text - r_image + self.height_margin, min=0
            ).mean()

            # ==================================================================
            # Angular contrastive loss: cosine similarity on unit vectors.
            # ==================================================================
            all_a_image = dist.gather_across_processes(a_image)
            all_a_text = dist.gather_across_processes(a_text)
            all_a_image = torch.cat(all_a_image, dim=0)
            all_a_text = torch.cat(all_a_text, dim=0)

            self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)
            _scale = self.logit_scale.exp()

            batch_size = image_feats.shape[0]
            targets = torch.arange(batch_size, device=image_feats.device)
            targets = targets + batch_size * self._rank

            angular_image_logits = _scale * (a_image @ all_a_text.T)
            angular_text_logits = _scale * (a_text @ all_a_image.T)

            angular_loss = 0.5 * (
                F.cross_entropy(angular_image_logits, targets)
                + F.cross_entropy(angular_text_logits, targets)
            )

            # ==================================================================
            # Total loss: only polar components.
            # ==================================================================
            loss = self.height_weight * height_loss + self.angular_weight * angular_loss

        return {
            "loss": loss,
            "logging": {
                "height_loss": height_loss,
                "angular_loss": angular_loss,
                "logit_scale": _scale,
                "curv": _curv,
                "r_image_mean": r_image.mean(),
                "r_text_mean": r_text.mean(),
            },
        }