"""Model zoo. Every model maps (B, L, C, H, W) -> (B, n_classes) logits.

  cnn_avg     small per-frame CNN, average over time (smallest)
  cnn_tcn     per-frame CNN + temporal convolution network (TinyRadarNN-style)
  mobilenet   MobileNetV3-Small per frame, ImageNet-pretrained or not
  vit_tiny    factorised spatial-then-temporal transformer (ViViT-style), tiny
"""
from __future__ import annotations

import torch.nn as nn

from .cnn import CNNAvg, CNNTCN
from .mobilenet import MobileNetFrames
from .vit import FactorisedViT

MODELS = ["cnn_avg", "cnn_tcn", "mobilenet", "mobilenet_pre", "vit_tiny"]


def build_model(name: str, in_shape: tuple[int, int, int, int], n_classes: int) -> nn.Module:
    L, C, H, W = in_shape
    if name == "cnn_avg":
        return CNNAvg(C, n_classes)
    if name == "cnn_tcn":
        return CNNTCN(C, n_classes)
    if name == "mobilenet":
        return MobileNetFrames(C, n_classes, pretrained=False)
    if name == "mobilenet_pre":
        return MobileNetFrames(C, n_classes, pretrained=True)
    if name == "vit_tiny":
        return FactorisedViT(C, H, W, L, n_classes)
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
