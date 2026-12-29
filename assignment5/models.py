#!/usr/bin/env python3
"""Small MLP, CNN and ViT used by Assignment 5.

The architectures follow the budget and structural constraints in handout
§§4.2--4.4.  No pretrained weights and no external vision-model packages are
used anywhere in this project.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallMLP(nn.Module):
    """Flatten -> 256 -> 256 -> 7, with BatchNorm after each hidden projection."""

    def __init__(self, num_classes: int = 7, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 28 * 28, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    """Three convolutional stages, 28 -> 14 -> 7, global average pooling.

    ``stage3`` returns the non-negative 7x7x192 map used by Grad-CAM.  The
    classifier has no flattened dense layer, so its spatial layout is preserved.
    """

    def __init__(self, num_classes: int = 7, widths: tuple[int, int, int] = (48, 96, 192)):
        super().__init__()
        w1, w2, w3 = widths

        def blk(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.stem = blk(3, w1)
        self.stage1 = nn.Sequential(blk(w1, w1), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(blk(w1, w2), blk(w2, w2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(blk(w2, w3), blk(w3, w3))
        self.head = nn.Linear(w3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class Block(nn.Module):
    """Pre-norm transformer block with four-head self-attention."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        h = self.norm1(x)
        a, w = self.attn(
            h, h, h, need_weights=need_weights, average_attn_weights=True
        )
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, w


class SmallViT(nn.Module):
    """patch 4 -> 7x7 tokens (+CLS), 4 layers, 4 heads, d=128.

    ``forward(..., return_attention=True)`` returns the logits and a list of
    per-layer attention matrices, each averaged over the four heads:
    ``(B, 50, 50)``.  Head averaging matches handout §4.7(b).
    """

    def __init__(self, num_classes: int = 7, img_size: int = 28, patch: int = 4,
                 dim: int = 128, depth: int = 4, heads: int = 4,
                 zero_pos_embed: bool = False):
        super().__init__()
        self.grid = img_size // patch
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)
        if zero_pos_embed:
            with torch.no_grad():
                self.pos_embed.zero_()
            self.pos_embed.requires_grad_(False)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls_token.expand(x.size(0), -1, -1), t], dim=1) + self.pos_embed
        attns = []
        for blk in self.blocks:
            t, w = blk(t, need_weights=return_attention)
            if return_attention:
                attns.append(w)
        logits = self.head(self.norm(t)[:, 0])
        return (logits, attns) if return_attention else logits


MODEL_REGISTRY = {"mlp": SmallMLP, "cnn": SmallCNN, "vit": SmallViT}


def build_model(model_name: str, model_kwargs: Optional[dict] = None,
                num_classes: int = 7) -> nn.Module:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model: {model_name}")
    kwargs = dict(model_kwargs or {})
    kwargs["num_classes"] = num_classes
    return MODEL_REGISTRY[model_name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
