"""Signal-level explanation of leakage: how similar are windows to each other?

If windows that share frames (or come from the same user) are much more
similar than windows from other users, a random split lets the model match
test windows to near-copies seen in training.

  python -m radarsplit.analysis --dataset soli --root DATA --strides 1 2 4 8 16
"""
from __future__ import annotations

import argparse

import numpy as np

from .data import load_dataset, make_windows, slice_window


def _vec(rs, idx, k):
    v = slice_window(rs, idx, k).ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def similarity_profile(rs, length: int, stride: int, n_pairs: int = 2000, seed: int = 0) -> dict:
    """Mean cosine similarity of window pairs: same recording (neighbours),
    same user + same class (other recording), different user + same class."""
    rng = np.random.default_rng(seed)
    idx = make_windows(rs, length, stride)
    out = {}
    nb = [k for k in range(len(idx) - 1) if idx.rec[k] == idx.rec[k + 1]]
    if nb:
        ks = rng.choice(nb, min(n_pairs, len(nb)), replace=False)
        out["neighbour_windows"] = float(np.mean([_vec(rs, idx, k) @ _vec(rs, idx, k + 1) for k in ks]))

    def pairs(cond):
        sims = []
        for _ in range(n_pairs * 5):
            a, b = rng.integers(len(idx), size=2)
            if idx.rec[a] != idx.rec[b] and idx.y[a] == idx.y[b] and cond(a, b):
                sims.append(_vec(rs, idx, a) @ _vec(rs, idx, b))
            if len(sims) >= n_pairs:
                break
        return float(np.mean(sims)) if sims else float("nan")

    out["same_user_same_class"] = pairs(lambda a, b: idx.user[a] == idx.user[b])
    out["other_user_same_class"] = pairs(lambda a, b: idx.user[a] != idx.user[b])
    out.update(length=length, stride=stride, overlap_frames=max(length - stride, 0))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="gesture")
    ap.add_argument("--length", type=int, default=16)
    ap.add_argument("--strides", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    a = ap.parse_args()
    rs = load_dataset(a.dataset, a.root, task=a.task)
    for s in a.strides:
        print(similarity_profile(rs, a.length, s))
