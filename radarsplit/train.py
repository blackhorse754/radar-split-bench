"""Train and evaluate models under each split protocol.

One run = (dataset, task, pool, protocol, model, fold, seed) and writes one
JSON file. Runs whose file already exists are skipped, so a crashed Kaggle
session can simply be restarted.

Example:
  python -m radarsplit.train --dataset soli --root /kaggle/input/soli \
      --protocols random_window random_recording loso --models cnn_avg cnn_tcn \
      --seeds 0 1 2 --out results
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from .baselines import EnergyThreshold, motion_feature
from .data import RecordingSet, load_dataset, make_windows, slice_window
from .efficiency import count_params
from .models import MODELS, build_model
from .splits import PROTOCOLS, leakage_report, make_folds

DEFAULT_WINDOWS = {"soli": (16, 4), "tinyradar": (3, 1)}  # (length, stride) in frames


# --------------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def channel_stats(rs: RecordingSet, rec_ids: np.ndarray, max_recs: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std computed on TRAINING recordings only."""
    ids = np.unique(rec_ids)
    if len(ids) > max_recs:  # a random subset is enough for mean/std and saves memory
        ids = np.random.default_rng(0).choice(ids, max_recs, replace=False)
    x = np.concatenate([rs.recordings[i].frames for i in ids]).astype(np.float32)
    mean = x.mean(axis=(0, 2, 3))
    std = x.std(axis=(0, 2, 3)) + 1e-6
    return mean[None, :, None, None], std[None, :, None, None]


class WindowDataset(Dataset):
    def __init__(self, rs, idx, rows, mean, std):
        self.rs, self.idx, self.rows, self.mean, self.std = rs, idx, rows, mean, std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        k = self.rows[i]
        w = (slice_window(self.rs, self.idx, k) - self.mean) / self.std
        return torch.from_numpy(w.astype(np.float32)), int(self.idx.y[k])


def metrics(y_true, y_pred, n_classes) -> dict:
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", labels=list(range(n_classes)), zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist(),
    )


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


# ---------------------------------------------------------------------- one run
def run_one(rs, idx, fold, model_name, seed, cfg) -> dict:
    set_seed(seed)
    n_classes = len(rs.class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    if model_name == "energy":  # classical presence baseline, no training loop
        def feats(rows):
            return motion_feature(np.stack([slice_window(rs, idx, k) for k in rows]))
        clf = EnergyThreshold().fit(feats(fold["train"]), idx.y[fold["train"]])
        test = metrics(idx.y[fold["test"]], clf.predict(feats(fold["test"])), n_classes)
        return dict(test=test, val=None, best_epoch=None, n_params=1, seconds=time.time() - t0)

    mean, std = channel_stats(rs, idx.rec[fold["train"]])
    mk = lambda rows, shuffle: DataLoader(  # noqa: E731
        WindowDataset(rs, idx, rows, mean, std), batch_size=cfg["batch_size"], shuffle=shuffle,
        num_workers=cfg["workers"], pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed))
    train_dl, val_dl, test_dl = mk(fold["train"], True), mk(fold["val"], False), mk(fold["test"], False)

    L, (C, H, W) = idx.length, rs.frame_shape
    model = build_model(model_name, (L, C, H, W), n_classes).to(device)
    counts = np.bincount(idx.y[fold["train"]], minlength=n_classes).astype(np.float32)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / n_classes, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)  # softmax over classes, on raw logits
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])

    best_f1, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        sched.step()
        val = metrics(*predict(model, val_dl, device), n_classes)
        history.append(dict(epoch=epoch, train_loss=total / n, val_macro_f1=val["macro_f1"]))
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = val["macro_f1"], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break

    model.load_state_dict(best_state)  # checkpoint chosen on validation only
    y_val, p_val = predict(model, val_dl, device)
    y_te, p_te = predict(model, test_dl, device)  # test evaluated exactly once
    test = metrics(y_te, p_te, n_classes)
    per_user = {u: float((p_te[idx.user[fold["test"]] == u] == y_te[idx.user[fold["test"]] == u]).mean())
                for u in np.unique(idx.user[fold["test"]])}
    return dict(test=test, val=metrics(y_val, p_val, n_classes), per_user_test_accuracy=per_user,
                best_epoch=best_epoch, history=history, n_params=count_params(model),
                seconds=time.time() - t0, device=str(device))


# ------------------------------------------------------------------------- grid
def run_grid(args) -> list[Path]:
    win_len, win_stride = args.window or DEFAULT_WINDOWS[args.dataset]
    cache = Path(args.cache) / f"{args.dataset}-{args.task}-{args.pool}.npz" if args.cache else None
    if cache and cache.exists():
        rs = RecordingSet.load(cache)
    else:
        rs = load_dataset(args.dataset, args.root, task=args.task, pool=args.pool)
        if cache:
            rs.save(cache)
    idx = make_windows(rs, win_len, win_stride)
    print(f"{rs.name}: {len(rs)} recordings, {len(idx)} windows, frame {rs.frame_shape}, "
          f"users {len(np.unique(idx.user))}, classes {len(rs.class_names)}")
    cfg = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience,
               workers=args.workers)
    written = []
    for protocol in args.protocols:
        try:
            folds = make_folds(idx, protocol, seed=0, n_folds=args.n_folds)  # same folds for all seeds/models
        except ValueError as e:
            print(f"skip {protocol}: {e}")
            continue
        if args.folds != ["all"]:
            folds = [f for f in folds if f["name"] in args.folds]
        for model_name in args.models:
            for fold in folds:
                for seed in args.seeds:
                    out = (Path(args.out) / rs.name / protocol / model_name / f"{fold['name']}_seed{seed}.json")
                    if out.exists():
                        continue
                    res = run_one(rs, idx, fold, model_name, seed, cfg)
                    res.update(dataset=args.dataset, task=args.task, pool=args.pool, protocol=protocol,
                               model=model_name, fold=fold["name"], seed=seed,
                               window=[win_len, win_stride], config=cfg,
                               leakage=leakage_report(idx, fold),
                               versions=dict(torch=torch.__version__, python=platform.python_version()))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(res, indent=1))
                    written.append(out)
                    t = res["test"]
                    print(f"{protocol:17s} {model_name:13s} {fold['name']:10s} seed{seed} "
                          f"acc={t['accuracy']:.3f} f1={t['macro_f1']:.3f} ({res['seconds']:.0f}s)")
    return written


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["soli", "tinyradar"])
    p.add_argument("--root", required=True, help="dataset folder")
    p.add_argument("--task", default="gesture", choices=["gesture", "presence"])
    p.add_argument("--pool", default="multi", choices=["multi", "single"])
    p.add_argument("--protocols", nargs="+", default=PROTOCOLS)
    p.add_argument("--models", nargs="+", default=["cnn_avg", "cnn_tcn"], help=f"{MODELS} or energy")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--folds", nargs="+", default=["all"], help="fold names, or 'all'")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--window", nargs=2, type=int, default=None, metavar=("LENGTH", "STRIDE"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="results")
    p.add_argument("--cache", default="cache", help="folder for preprocessed data ('' to disable)")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_grid(parse_args())
