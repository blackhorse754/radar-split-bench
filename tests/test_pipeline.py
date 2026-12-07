"""End-to-end checks on synthetic data written in the real file formats.

Run with:  pytest -q
"""
import json

import numpy as np
import pytest
import torch

from radarsplit.data import load_dataset, make_windows
from radarsplit.data.base import RecordingSet
from radarsplit.data.synthetic import make_synthetic_soli, make_synthetic_tinyradar
from radarsplit.efficiency import profile
from radarsplit.models import MODELS, build_model
from radarsplit.splits import leakage_report, make_folds
from radarsplit.train import parse_args, run_grid


@pytest.fixture(scope="session")
def soli_root(tmp_path_factory):
    return make_synthetic_soli(tmp_path_factory.mktemp("soli"), instances=3)


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory):
    return make_synthetic_tinyradar(tmp_path_factory.mktemp("tiny"), people=5, instances=3)


# ------------------------------------------------------------------ loaders
def test_soli_loader(soli_root):
    rs = load_dataset("soli", soli_root, pool="multi")
    assert rs.frame_shape == (4, 32, 32)
    assert len({r.user for r in rs.recordings}) == 10
    assert {r.label for r in rs.recordings} == set(range(11))
    single = load_dataset("soli", soli_root, pool="single")
    assert {r.user for r in single.recordings} == {"single"}
    assert len({r.session for r in single.recordings}) == 5


def test_tinyradar_loader(tiny_root):
    g = load_dataset("tinyradar", tiny_root, task="gesture")
    assert g.frame_shape == (2, 32, 64) and len(g.class_names) == 11
    assert len({r.user for r in g.recordings}) == 5
    p = load_dataset("tinyradar", tiny_root, task="presence")
    assert set(np.bincount([r.label for r in p.recordings])) == {3 * 5, 12 * 3 * 5}
    s = load_dataset("tinyradar", tiny_root, task="gesture", pool="single")
    assert len({r.session for r in s.recordings}) == 3 and len({r.user for r in s.recordings}) == 1


def test_cache_roundtrip(soli_root, tmp_path):
    rs = load_dataset("soli", soli_root)
    rs.save(tmp_path / "c.npz")
    rs2 = RecordingSet.load(tmp_path / "c.npz")
    assert len(rs2) == len(rs) and rs2.recordings[5].rec_id == rs.recordings[5].rec_id
    assert np.array_equal(rs2.recordings[5].frames, rs.recordings[5].frames)


# ------------------------------------------------------------------- splits
def _check(idx, fold):
    a, b, c = (set(fold[k]) for k in ("train", "val", "test"))
    assert not (a & b) and not (a & c) and not (b & c), "splits must be disjoint"
    assert len(a | b | c) == len(idx), "every window used exactly once"


def test_protocol_guarantees(soli_root):
    idx = make_windows(load_dataset("soli", soli_root), 16, 4)
    for fold in make_folds(idx, "random_window"):
        _check(idx, fold)
    assert leakage_report(idx, make_folds(idx, "random_window")[0])["test_windows_overlapping_train"] > 0
    for fold in make_folds(idx, "random_recording"):
        _check(idx, fold)
        assert leakage_report(idx, fold)["shared_recordings"] == 0
    for fold in make_folds(idx, "loso"):
        _check(idx, fold)
        assert len(np.intersect1d(idx.user[fold["test"]], idx.user[fold["train"]])) == 0
        assert len(np.intersect1d(idx.user[fold["test"]], idx.user[fold["val"]])) == 0
    single = make_windows(load_dataset("soli", soli_root, pool="single"), 16, 4)
    for fold in make_folds(single, "cross_session"):
        _check(single, fold)
        assert leakage_report(single, fold)["shared_sessions"] == 0
    with pytest.raises(ValueError):
        make_folds(idx, "cross_session")  # multi-user pool is not valid here


# ------------------------------------------------------------------- models
@pytest.mark.parametrize("name", [m for m in MODELS if m != "mobilenet_pre"])
@pytest.mark.parametrize("shape", [(16, 4, 32, 32), (3, 2, 32, 64)])
def test_models_forward(name, shape):
    m = build_model(name, shape, 11)
    assert m(torch.randn(2, *shape)).shape == (2, 11)


def test_efficiency():
    r = profile("vit_tiny", (16, 4, 32, 32), 11, latency=False)
    assert r["params"] < 500_000 and r["macs"] > r["params"]


# ---------------------------------------------------------------- training
def test_train_grid_and_resume(soli_root, tmp_path):
    argv = ["--dataset", "soli", "--root", str(soli_root), "--protocols", "random_window", "loso",
            "--models", "cnn_avg", "--seeds", "0", "--folds", "fold0", "out_s2", "--epochs", "2",
            "--workers", "0", "--out", str(tmp_path / "res"), "--cache", str(tmp_path / "cache")]
    written = run_grid(parse_args(argv))
    assert len(written) == 2
    r = json.loads(written[0].read_text())
    assert {"test", "val", "leakage", "n_params"} <= set(r)
    assert run_grid(parse_args(argv)) == []  # resume: nothing re-run


def test_energy_baseline(tiny_root, tmp_path):
    argv = ["--dataset", "tinyradar", "--root", str(tiny_root), "--task", "presence",
            "--protocols", "loso", "--models", "energy", "--seeds", "0", "--out", str(tmp_path), "--cache", ""]
    written = run_grid(parse_args(argv))
    assert len(written) == 5
    assert json.loads(written[0].read_text())["test"]["balanced_accuracy"] > 0.5
