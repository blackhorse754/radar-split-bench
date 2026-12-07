"""The four evaluation protocols compared in the paper.

All protocols use the *same* windows. Only the assignment of windows to
train / validation / test changes, so any difference in accuracy comes from
the split alone.

  P1 random_window     windows shuffled freely. Overlapping windows from the
                       same recording can land in train and test.
  P2 random_recording  whole recordings shuffled. No recording is split, but
                       every user appears in train and test.
                       (Soli's official split file is of this type.)
  P3 cross_session     leave one session out, for a single user recorded in
                       several sessions (use pool="single").
  P4 loso              leave one subject out: the test user is never seen in
                       training or validation.
"""
from __future__ import annotations

import numpy as np

from .data.base import WindowIndex

PROTOCOLS = ["random_window", "random_recording", "cross_session", "loso"]


def _group_folds(groups: np.ndarray, n_folds: int, val_frac: float, rng) -> list[dict]:
    """K-fold over unique groups. Validation groups are drawn from the
    training part, so validation never overlaps test."""
    uniq = rng.permutation(np.unique(groups))
    chunks = np.array_split(uniq, n_folds)
    folds = []
    for k, test_g in enumerate(chunks):
        rest = rng.permutation(np.setdiff1d(uniq, test_g))
        n_val = max(1, int(round(val_frac * len(rest))))
        val_g = rest[:n_val]
        folds.append(dict(
            name=f"fold{k}",
            test=np.flatnonzero(np.isin(groups, test_g)),
            val=np.flatnonzero(np.isin(groups, val_g)),
            train=np.flatnonzero(~np.isin(groups, np.concatenate([test_g, val_g]))),
        ))
    return folds


def _leave_one_out(groups: np.ndarray) -> list[dict]:
    """Each group is the test set once. The next group (cyclically) is
    validation, so model selection never sees the test group."""
    uniq = np.unique(groups)
    if len(uniq) < 3:
        raise ValueError(f"need >= 3 groups for leave-one-out, got {list(uniq)}")
    folds = []
    for k, g in enumerate(uniq):
        v = uniq[(k + 1) % len(uniq)]
        folds.append(dict(
            name=f"out_{g}",
            test=np.flatnonzero(groups == g),
            val=np.flatnonzero(groups == v),
            train=np.flatnonzero((groups != g) & (groups != v)),
        ))
    return folds


def make_folds(idx: WindowIndex, protocol: str, seed: int = 0, n_folds: int = 5,
               val_frac: float = 0.15) -> list[dict]:
    rng = np.random.default_rng(seed)
    if protocol == "random_window":
        return _group_folds(np.arange(len(idx)), n_folds, val_frac, rng)
    if protocol == "random_recording":
        return _group_folds(idx.rec_id, n_folds, val_frac, rng)
    if protocol == "cross_session":
        if len(np.unique(idx.user)) != 1:
            raise ValueError("cross_session expects a single-user pool (pool='single')")
        return _leave_one_out(idx.session)
    if protocol == "loso":
        return _leave_one_out(idx.user)
    raise ValueError(f"unknown protocol {protocol!r}; choose from {PROTOCOLS}")


def leakage_report(idx: WindowIndex, fold: dict) -> dict:
    """How much the training and test sets share. Saved with every result."""
    tr, te = fold["train"], fold["test"]
    shared_recs = np.intersect1d(idx.rec_id[tr], idx.rec_id[te])
    # windows in test that overlap in time with a training window of the same recording
    overlap = 0
    if len(shared_recs):
        tr_by_rec: dict = {}
        for r, s in zip(idx.rec[tr], idx.start[tr]):
            tr_by_rec.setdefault(r, []).append(s)
        for r, s in zip(idx.rec[te], idx.start[te]):
            if any(abs(s - t) < idx.length for t in tr_by_rec.get(r, ())):
                overlap += 1
    return dict(
        shared_users=int(len(np.intersect1d(idx.user[tr], idx.user[te]))),
        shared_sessions=int(len(np.intersect1d(idx.session[tr], idx.session[te]))),
        shared_recordings=int(len(shared_recs)),
        test_windows_overlapping_train=int(overlap),
        n_train=int(len(tr)), n_val=int(len(fold["val"])), n_test=int(len(te)),
    )
