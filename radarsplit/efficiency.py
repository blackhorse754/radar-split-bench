"""Model cost: parameters, MACs, size estimates, CPU latency.

  python -m radarsplit.efficiency --in-shape 16 4 32 32 --classes 11

MACs are counted with forward hooks on Conv, Linear and attention layers.
INT8 size is an estimate (1 byte per parameter). CPU latency is measured at
batch size 1 on one thread. It is a relative comparison, not microcontroller
latency: say so in the paper.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from .models import MODELS, build_model


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_macs(model: nn.Module, x: torch.Tensor) -> int:
    total = [0]

    def conv(m, i, o):
        k = m.weight[0].numel()  # (cin/groups) * kernel
        total[0] += o.numel() * k

    def lin(m, i, o):
        total[0] += o.numel() * m.in_features

    def mha(m, i, o):
        q = i[0]  # (B, N, D) with batch_first
        B, N, D = q.shape
        total[0] += B * N * 4 * D * D + 2 * B * N * N * D  # projections + attention

    hooks = []
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            hooks.append(m.register_forward_hook(conv))
        elif isinstance(m, nn.Linear) and not isinstance(m, nn.modules.linear.NonDynamicallyQuantizableLinear):
            hooks.append(m.register_forward_hook(lin))
        elif isinstance(m, nn.MultiheadAttention):
            hooks.append(m.register_forward_hook(mha))
    # train mode: PyTorch's fused transformer fast path (eval only) would skip the hooks
    model.train()
    with torch.no_grad():
        model(x)
    model.eval()
    for h in hooks:
        h.remove()
    return int(total[0] / x.shape[0])


def cpu_latency_ms(model: nn.Module, x: torch.Tensor, runs: int = 50) -> float:
    torch.set_num_threads(1)
    model = model.cpu().eval()
    x = x[:1].cpu()
    with torch.no_grad():
        for _ in range(5):
            model(x)
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def profile(name: str, in_shape, n_classes: int, latency: bool = True) -> dict:
    model = build_model(name, tuple(in_shape), n_classes)
    x = torch.randn(1, *in_shape)
    p = count_params(model)
    out = dict(model=name, in_shape=list(in_shape), params=p, macs=count_macs(model, x),
               size_fp32_kb=p * 4 / 1024, size_int8_kb_est=p / 1024)
    if latency:
        out["cpu_latency_ms"] = cpu_latency_ms(model, x)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-shape", nargs=4, type=int, required=True, metavar=("L", "C", "H", "W"))
    ap.add_argument("--classes", type=int, required=True)
    ap.add_argument("--models", nargs="+", default=[m for m in MODELS if m != "mobilenet_pre"])
    ap.add_argument("--out", default=None, help="write JSON here")
    a = ap.parse_args()
    rows = [profile(m, a.in_shape, a.classes) for m in a.models]
    for r in rows:
        print(f"{r['model']:13s} params={r['params']:>9,d}  MACs={r['macs']:>12,d}  "
              f"int8~{r['size_int8_kb_est']:8.1f} KB  cpu={r['cpu_latency_ms']:.2f} ms")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
