"""Builds the learning notebooks 00-04. Run:  python notebooks/learn/_build.py
(Edit this file, not the .ipynb files, so all notebooks share the same setup cell.)"""
import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = r'''# ---- SETUP (identical in every notebook) ---------------------------------
import os, sys, glob, shutil, subprocess
IN_KAGGLE = os.path.exists("/kaggle")
REPO_URL = "https://github.com/YOUR-USERNAME/radar-split-bench.git"   # only used if the code is not a Kaggle input

def find_code(base="/kaggle/input"):
    """The code uploaded as a Kaggle Dataset: any folder under `base` that has pyproject.toml + radarsplit/."""
    for p in sorted(glob.glob(f"{base}/**/pyproject.toml", recursive=True)):
        if os.path.isdir(os.path.join(os.path.dirname(p), "radarsplit")):
            return os.path.dirname(p)
    return None

def find_soli(base="/kaggle/input"):
    """Folder that contains the Soli files named like 0_2_0.h5 (gesture_session_instance)."""
    code = find_code(base)
    hits = [h for h in glob.glob(f"{base}/**/[0-9]*_[0-9]*_[0-9]*.h5", recursive=True)
            if not (code and h.startswith(code))]   # ignore any test data inside the code folder
    if not hits:
        return None
    # common parent of all .h5 files (works for flat or nested downloads)
    return os.path.commonpath([os.path.dirname(h) for h in hits])

def find_tinyradar(base="/kaggle/input"):
    """Folder that directly contains p1/, p2/, ... with *_1s.npy files."""
    code = find_code(base)
    for p in sorted(glob.glob(f"{base}/**/p1/*_1s.npy", recursive=True)):
        if code and p.startswith(code):
            continue
        return os.path.dirname(os.path.dirname(p))
    return None

if IN_KAGGLE:
    CODE = "/kaggle/working/radar-split-bench"
    if not os.path.exists(CODE):
        src = find_code()
        if src:   # Option A: code uploaded as a Kaggle Dataset (no GitHub needed)
            print("code from Kaggle input:", src)
            shutil.copytree(src, CODE)
        else:     # Option B: code from GitHub
            url = REPO_URL
            try:  # private repo: add a Kaggle secret called GITHUB_TOKEN
                from kaggle_secrets import UserSecretsClient
                url = url.replace("https://", "https://" + UserSecretsClient().get_secret("GITHUB_TOKEN") + "@")
            except Exception:
                pass
            subprocess.run(["git", "clone", "--depth", "1", url, CODE], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", CODE], check=True)
    sys.path.insert(0, CODE)
    os.chdir(CODE)

# Where the data lives: found automatically. If a line prints None, set the path by hand,
# e.g. SOLI_ROOT = "/kaggle/input/<your-soli-dataset>"   (copy the path from the Data panel).
SOLI_ROOT = find_soli() if IN_KAGGLE else "data/soli"
TINY_ROOT = find_tinyradar() if IN_KAGGLE else "data/tinyradar"
print("SOLI_ROOT =", SOLI_ROOT)
print("TINY_ROOT =", TINY_ROOT)
if IN_KAGGLE and TINY_ROOT is None:
    print("  TinyRadar not found in the expected layout (p1/<Gesture>_1s.npy). Run:\n"
          "  !python scripts/inspect_data.py /kaggle/input/<your-tinyradar-dataset>\n"
          "  and send me the output.")
WORK = "/kaggle/working" if IN_KAGGLE else os.path.abspath("work")

# Practice mode: True = use small synthetic data in the real formats (no download needed).
USE_SYNTHETIC = os.environ.get("RADAR_SYNTHETIC") == "1"
if USE_SYNTHETIC:
    from radarsplit.data.synthetic import make_synthetic_soli, make_synthetic_tinyradar
    SOLI_ROOT, TINY_ROOT = f"{WORK}/synthetic/soli", f"{WORK}/synthetic/tinyradar"
    if not os.path.exists(SOLI_ROOT):
        make_synthetic_soli(SOLI_ROOT, instances=3)
        make_synthetic_tinyradar(TINY_ROOT, people=5, instances=3)

import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from radarsplit.data import load_dataset, make_windows, RecordingSet

def get_data(dataset, task="gesture", pool="multi"):
    """Load a dataset once, then reuse the cached copy (same cache as the training script)."""
    cache = f"{WORK}/cache/{dataset}-{task}-{pool}.npz"
    if os.path.exists(cache):
        return RecordingSet.load(cache)
    root = SOLI_ROOT if dataset == "soli" else TINY_ROOT
    rs = load_dataset(dataset, root, task=task, pool=pool)
    rs.save(cache)
    return rs

print("Kaggle:", IN_KAGGLE, "| synthetic practice data:", USE_SYNTHETIC, "| GPU:", torch.cuda.is_available())
'''

NOTES = "### ✍️ Your notes\n*Double-click and write your answers here. These notes become your paper's methods and results text later.*\n\n- \n"


def nb(cells):
    out = []
    for i, (kind, src) in enumerate(cells):
        c = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": src.strip("\n")}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


M = lambda s: ("markdown", s)  # noqa: E731
C = lambda s: ("code", s)      # noqa: E731

# =============================================================================
NB00 = [
M(r'''# Step 0: Set up, and look at the data

**Goal:** get the code running, and *see* what radar gesture data looks like before training anything.

**You will learn:**
- how the datasets are organised (users, sessions, recordings, frames)
- what a Range-Doppler sequence looks like
- why recognising gestures from a *new person* is harder than from a known one

**Time:** about 15 minutes. CPU is enough for this notebook.

> **How to use these notebooks:** run one cell at a time (Shift+Enter). Read the text *before* each cell, and the output *after*. At the end of each notebook, answer the questions in the "Your notes" cell.'''),
M("## 0.1 Setup\nClones your GitHub repo, installs it, and sets the data paths. **Edit `REPO_URL` and the two data paths once.** If you haven't uploaded the data yet, set the environment variable `RADAR_SYNTHETIC=1` (or set `USE_SYNTHETIC = True` in the cell) to practise on fake data in the same format."),
C(SETUP),
M("## 0.2 Self-test\nThe repo has automatic tests that check the loaders, splits, models and training loop on synthetic data. If anything here fails, stop and fix it first. **Expect:** `15 passed`."),
C("!python -m pytest -q 2>&1 | tail -3"),
M("## 0.3 Is the data where the code expects it?\nThis prints the folders and array shapes. Compare with what the loaders expect:\n- **Soli:** files named `gesture_session_instance.h5`, each with `ch0`..`ch3` of shape `(frames, 1024)`\n- **TinyRadar:** folders `p1/`, `p2/`, … and `p0_1/`, …, with files like `Push_1s.npy` of shape `(instances, sweeps, range_points, sensors)`\n\n⚠️ If TinyRadar looks different, **stop and send this output**; the loader needs a small change."),
C('!python scripts/inspect_data.py "$SOLI_ROOT" | head -12\n!python scripts/inspect_data.py "$TINY_ROOT" | head -20'),
M("## 0.4 Load Soli\nOne **recording** = one performance of one gesture by one person. It's a short video of Range-Doppler frames with shape `(frames, channels, 32, 32)`. Soli has 4 channels (one per receiving antenna).\n\nWe use the **multi-user pool**: 10 people (one session each), gestures 0–10."),
C(r'''soli = get_data("soli")
recs = soli.recordings
print(len(recs), "recordings | frame shape (channels, H, W):", soli.frame_shape)
info = pd.DataFrame({"user": [r.user for r in recs], "gesture": [r.label for r in recs],
                     "frames": [len(r.frames) for r in recs]})
print("\nRecordings per user (rows) and gesture (columns):")
pd.crosstab(info.user, info.gesture)'''),
C(r'''info.frames.hist(bins=30)
plt.xlabel("frames per recording"); plt.ylabel("count"); plt.title("Soli recording lengths"); plt.show()
print(info.frames.describe().round(1))'''),
M("**Look:** is every user × gesture cell about the same size (a balanced dataset)? How long is a typical recording? We'll cut recordings into 16-frame windows in Step 1, so this matters."),
M("## 0.5 What one gesture looks like over time\nEach small image is one frame (channel 0). Brightness = strength of the radar echo. A gesture is the *change* across frames."),
C(r'''def show_sequence(rec, n=8, channel=0, ax_row=None, title=""):
    idx = np.linspace(0, len(rec.frames) - 1, n).astype(int)
    for a, i in zip(ax_row, idx):
        a.imshow(rec.frames[i, channel].astype(float), cmap="viridis")
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"t={i}", fontsize=8)
    ax_row[0].set_ylabel(title, fontsize=9)

pick = [next(r for r in recs if r.label == g) for g in (0, 4, 6)]
fig, axes = plt.subplots(len(pick), 8, figsize=(13, 5))
for row, r in zip(axes, pick):
    show_sequence(r, ax_row=row, title=f"gesture {r.label}\n{r.user}")
plt.tight_layout(); plt.show()'''),
M("## 0.6 The key picture: the *same* gesture by *different* people\nEach image is the time-average of one recording of **gesture 0**, one per user. If they look very different, a model trained on some people may struggle with a new person. That's exactly what leave-one-subject-out tests."),
C(r'''users = sorted({r.user for r in recs})
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for a, u in zip(axes.ravel(), users):
    r = next(r for r in recs if r.user == u and r.label == 0)
    a.imshow(r.frames[:, 0].astype(float).mean(0), cmap="viridis"); a.set_title(u); a.axis("off")
plt.suptitle("Gesture 0, time-averaged, one recording per user"); plt.tight_layout(); plt.show()'''),
M("## 0.7 TinyRadar (gesture + presence)\nTinyRadar stores raw radar sweeps. The loader turns each gesture instance into a few Range-Doppler frames (an FFT over 32 sweeps, every 16 sweeps), giving frames of shape `(2 sensors, 32 Doppler bins, 64 range bins)`.\n\nThe **presence task** = NoHand (0) vs any hand (1). Note the class imbalance, which is why we report **balanced accuracy** and **macro-F1**, not only accuracy.\n\n*The first run preprocesses the data and can take several minutes; after that it's cached.*"),
C(r'''try:
    tiny = get_data("tinyradar", task="gesture")
    pres = get_data("tinyradar", task="presence")
    print("gesture:", len(tiny), "instances, frame shape", tiny.frame_shape, "| users:", len({r.user for r in tiny.recordings}))
    print("presence class counts (0=no hand, 1=hand):", np.bincount([r.label for r in pres.recordings]))
    r = tiny.recordings[0]
    fig, axes = plt.subplots(1, len(r.frames), figsize=(3 * len(r.frames), 3))
    for t, a in enumerate(np.atleast_1d(axes)):
        a.imshow(r.frames[t, 0].astype(float), aspect="auto"); a.set_title(f"{tiny.class_names[r.label]} t={t}")
        a.set_xlabel("range bin"); a.set_ylabel("Doppler bin")
    plt.tight_layout(); plt.show()
except Exception as e:
    print("TinyRadar not loaded:", e, "\n-> check the layout with the inspect cell above.")'''),
M(NOTES + r'''
**Questions:**
1. How many recordings and users does Soli have? Is it balanced?
2. How many frames does a typical Soli recording have?
3. In 0.6, does the same gesture look similar or different across people? What does that suggest about testing on a *new* person?
4. For TinyRadar presence, what's the ratio of hand to no-hand samples? Why would plain accuracy be misleading here?'''),
]

# =============================================================================
NB01 = [
M(r'''# Step 1: Windows, splits, and where leakage comes from

**Goal:** understand the four evaluation protocols *before* training, and measure how much training and test data overlap under each.

**You will learn:**
- what a **window** is, and why overlapping windows are near-copies of each other
- how P1–P4 split the same windows differently
- how to read a **leakage report**

**Time:** about 10 minutes, CPU only.'''),
C(SETUP),
M("## 1.1 From recordings to windows\nModels see fixed-length **windows** of `L` frames, taken every `S` frames (the *stride*). With `L=16, S=4`, neighbouring windows share 12 of their 16 frames: they're almost the same input."),
C(r'''soli = get_data("soli")
L, S = 16, 4
idx = make_windows(soli, L, S)
print(f"{len(soli)} recordings -> {len(idx)} windows (length {L}, stride {S})")
print("windows per recording: mean", round(len(idx) / len(soli), 1))

# Draw the windows of one recording as bars on a timeline
r0 = idx.rec[0]
starts = idx.start[idx.rec == r0]
fig, ax = plt.subplots(figsize=(9, 0.4 * len(starts) + 1))
for i, s in enumerate(starts):
    ax.barh(i, L, left=s, height=0.6)
ax.set_xlabel("frame"); ax.set_ylabel("window #"); ax.set_title(f"Windows of one recording ({len(soli.recordings[r0].frames)} frames)")
plt.show()'''),
M("## 1.2 The four protocols\n| | Protocol | Split unit | Same people in train and test? |\n|---|---|---|---|\n| P1 | `random_window` | single windows | yes, and overlapping windows too |\n| P2 | `random_recording` | whole recordings | yes |\n| P3 | `cross_session` | sessions of one person | same person, different day |\n| P4 | `loso` | people | **no**: the test person is never seen |\n\nThe **windows are identical** in every protocol; only *which windows go to training and test* changes. So any accuracy difference is caused by the split alone.\n\nThe next cell makes fold 1 of each protocol and prints the **leakage report**: what training and test share."),
C(r'''from radarsplit.splits import make_folds, leakage_report

rows = []
for protocol in ["random_window", "random_recording", "loso"]:
    fold = make_folds(idx, protocol, seed=0)[0]
    rows.append(dict(protocol=protocol, fold=fold["name"], **leakage_report(idx, fold)))
report = pd.DataFrame(rows).set_index("protocol")
report["% test windows overlapping train"] = (100 * report.test_windows_overlapping_train / report.n_test).round(1)
report'''),
M("**Read it like this:**\n- `shared_users`: how many people appear in both training and test (LOSO must be 0)\n- `shared_recordings`: recordings split across training and test (only P1 > 0)\n- `% test windows overlapping train`: test windows that share frames with a training window. **This is the near-copy leak.**"),
M("## 1.3 Same check for one person over several sessions (P3)\nP3 needs one person recorded on several occasions, so it uses Soli's single-user pool (sessions 0, 1, 4, 7, 14)."),
C(r'''soli_single = get_data("soli", pool="single")
idx_s = make_windows(soli_single, L, S)
rows = []
for protocol in ["random_window", "random_recording", "cross_session"]:
    fold = make_folds(idx_s, protocol, seed=0)[0]
    rows.append(dict(protocol=protocol, **leakage_report(idx_s, fold)))
pd.DataFrame(rows).set_index("protocol")'''),
M("## 1.4 *Why* overlap leaks: how similar are windows?\nWe measure the cosine similarity (1 = identical) between pairs of windows:\n- **neighbour windows**: next to each other in the same recording\n- **same user, same gesture**: different recording, same person\n- **other user, same gesture**: different person\n\nIf neighbours are far more similar than other-user pairs, a P1 model can 'recognise' a test window just by matching it to its near-copy in training."),
C(r'''from radarsplit.analysis import similarity_profile
sims = pd.DataFrame([similarity_profile(soli, L, s, n_pairs=500) for s in (1, 4, 8, 16)])
sims[["stride", "overlap_frames", "neighbour_windows", "same_user_same_class", "other_user_same_class"]].round(3)'''),
M("## 1.5 Try it yourself\nChange the stride to `16` (no overlap) and re-run 1.1 and 1.2. **Predict first:** what will happen to `% test windows overlapping train` under P1?"),
M(NOTES + r'''
**Questions:**
1. With L=16 and S=4, how many frames do neighbouring windows share?
2. Under P1, what percentage of test windows overlap a training window? Under P2? Under LOSO?
3. Under P2, are users shared between training and test? Why is that still a leak, even with no shared recordings?
4. In 1.4, how much more similar are neighbour windows than other-user windows? What do you expect this to do to P1 accuracy?
5. Soli's official split puts all 10 users in training and test. Which protocol does that correspond to?'''),
]

# =============================================================================
NB02 = [
M(r'''# Step 2: Train one model yourself, then see the gap

**Goal:** train a small model *with the training loop written out in front of you*, first under the leaky P1 protocol, then under the honest LOSO protocol, and compare.

**You will learn:**
- every step of a correct training loop (and which thesis bugs each step avoids)
- how to read learning curves, a confusion matrix and per-user accuracy
- the size of the gap with your own eyes

**Time:** about 10–20 minutes on a Kaggle GPU. **Turn the GPU on:** Settings → Accelerator.'''),
C(SETUP),
C(r'''from torch.utils.data import DataLoader
from radarsplit.splits import make_folds, leakage_report
from radarsplit.models import build_model
from radarsplit.train import WindowDataset, channel_stats, metrics, predict, set_seed

soli = get_data("soli")
idx = make_windows(soli, 16, 4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = int(os.environ.get("RADAR_EPOCHS", 20))
print("device:", device, "| epochs:", EPOCHS)'''),
M(r'''## 2.1 The training loop, step by step
Read the comments. Each `FIX` marks a thesis bug that this loop avoids.

| Step | What | Why |
|---|---|---|
| 1 | normalise with **training-set** mean/std | stats from test data would leak test information |
| 2 | build the model | `cnn_avg` is about 25k parameters (about 24 KB at INT8) |
| 3 | `CrossEntropyLoss` on raw outputs | it applies softmax over **classes** internally (thesis: softmax over the batch, then a loss that expects raw scores) |
| 4 | each epoch: train, then score the **validation** set | validation follows the same protocol as test |
| 5 | keep the epoch with the best validation macro-F1 | chosen without looking at test |
| 6 | evaluate the **test set once** | (thesis: the best value over epochs was reported) |'''),
C(r'''def train_and_test(fold, model_name="cnn_avg", epochs=EPOCHS, seed=0, batch_size=64):
    set_seed(seed)                                                # same result every run
    n_classes = len(soli.class_names)

    # 1. normalisation from TRAINING windows only
    mean, std = channel_stats(soli, idx.rec[fold["train"]])
    def loader(rows, shuffle):
        return DataLoader(WindowDataset(soli, idx, rows, mean, std), batch_size=batch_size, shuffle=shuffle)
    train_dl, val_dl, test_dl = loader(fold["train"], True), loader(fold["val"], False), loader(fold["test"], False)

    # 2. model
    model = build_model(model_name, (idx.length,) + soli.frame_shape, n_classes).to(device)

    # 3. loss on raw logits (FIX: thesis applied softmax over the batch and BCE-with-logits on top)
    loss_fn = torch.nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    history, best_f1, best_state = [], -1, None
    for epoch in range(epochs):
        # 4a. train
        model.train(); total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            total += loss.item() * len(y); n += len(y)   # FIX: average per sample, not x batch size / n batches
        # 4b. validate (FIX: loss/metrics on real predictions over the WHOLE val set)
        val = metrics(*predict(model, val_dl, device), n_classes)
        history.append(dict(epoch=epoch, train_loss=total / n, val_macro_f1=val["macro_f1"]))
        # 5. remember the best epoch by VALIDATION score
        if val["macro_f1"] > best_f1:
            best_f1, best_state = val["macro_f1"], {k: v.clone() for k, v in model.state_dict().items()}

    # 6. test ONCE with the chosen checkpoint (FIX: thesis reported the max over epochs)
    model.load_state_dict(best_state)
    y_true, y_pred = predict(model, test_dl, device)
    return pd.DataFrame(history), metrics(y_true, y_pred, n_classes), y_true, y_pred'''),
M("## 2.2 Run under P1 (random windows): the leaky protocol"),
C(r'''fold_p1 = make_folds(idx, "random_window", seed=0)[0]
print(leakage_report(idx, fold_p1))
hist_p1, test_p1, yt_p1, yp_p1 = train_and_test(fold_p1)
print(f"P1 test: accuracy {test_p1['accuracy']:.3f} | macro-F1 {test_p1['macro_f1']:.3f}")'''),
M("## 2.3 Run under LOSO: the honest protocol\nOne fold = one person held out. We pick the first fold here; the full experiment (Step 3) runs all 10 people."),
C(r'''fold_lo = make_folds(idx, "loso", seed=0)[0]
print("held-out person:", fold_lo["name"], "|", leakage_report(idx, fold_lo))
hist_lo, test_lo, yt_lo, yp_lo = train_and_test(fold_lo)
print(f"LOSO test: accuracy {test_lo['accuracy']:.3f} | macro-F1 {test_lo['macro_f1']:.3f}")'''),
M("## 2.4 Compare"),
C(r'''fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for h, name in [(hist_p1, "P1 random_window"), (hist_lo, "LOSO")]:
    ax[0].plot(h.epoch, h.train_loss, label=name); ax[1].plot(h.epoch, h.val_macro_f1, label=name)
ax[0].set_title("training loss"); ax[1].set_title("validation macro-F1")
for a in ax: a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.show()

print(pd.DataFrame({"P1 random_window": test_p1, "LOSO (one person)": test_lo}).loc[["accuracy", "balanced_accuracy", "macro_f1"]].round(3))
print(f"\nGap (P1 - LOSO) in macro-F1: {100 * (test_p1['macro_f1'] - test_lo['macro_f1']):.1f} points")'''),
M("## 2.5 Where does the LOSO model go wrong?\nRows = true gesture, columns = predicted. Off-diagonal cells are confusions. Which gestures get mixed up for the unseen person?"),
C(r'''from sklearn.metrics import ConfusionMatrixDisplay
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_predictions(yt_p1, yp_p1, ax=ax[0], colorbar=False, normalize="true", values_format=".1f")
ConfusionMatrixDisplay.from_predictions(yt_lo, yp_lo, ax=ax[1], colorbar=False, normalize="true", values_format=".1f")
ax[0].set_title("P1 random_window"); ax[1].set_title("LOSO")
plt.tight_layout(); plt.show()'''),
M("## 2.6 Try it yourself\n- Replace `\"cnn_avg\"` with `\"cnn_tcn\"` or `\"vit_tiny\"` in 2.2 and 2.3. Is the gap bigger or smaller for a model that looks at time?\n- Try another LOSO fold: `make_folds(idx, \"loso\")[3]`. Is every person equally hard?"),
M(NOTES + r'''
**Questions:**
1. P1 macro-F1 = ? LOSO macro-F1 = ? Gap = ? points.
2. Do the validation curves differ? Does P1 validation look "too good" compared with LOSO?
3. Which gestures does the LOSO model confuse most? Are they physically similar movements?
4. Name three fixes in the loop compared with the thesis code, and why each one matters.
5. In one sentence: why can't the P1 number be reported as "accuracy for new users"?'''),
]

# =============================================================================
NB03 = [
M(r'''# Step 3: The full experiments

**Goal:** run every protocol × model × fold × seed. This is the data for the paper.

Now you know what one run does (Step 2), so we use the script `radarsplit/train.py`. It runs the same loop, for every combination, and saves one result file per run in `results/`.

**How to run this on Kaggle:**
1. Turn on **GPU** and **Internet** (Internet is needed for the ImageNet-pretrained MobileNet).
2. Run 3.1 interactively to check timing.
3. Then **Save Version → Save & Run All (Commit)**. It runs in the background for up to about 12 hours.
4. If it stops before finishing, add this notebook's previous **output** as an input, run 3.2 to copy old results in, and run again. Finished runs are skipped.'''),
C(SETUP),
C(r'''QUICK = USE_SYNTHETIC   # practice mode: tiny run so you can test the notebook
MODELS = "cnn_avg cnn_tcn" if QUICK else "cnn_avg cnn_tcn vit_tiny mobilenet mobilenet_pre"
SEEDS = "0" if QUICK else "0 1 2"
EPOCHS = 2 if QUICK else 30
FOLDS = "--folds fold0 out_s2 out_s0 out_p1 out_s1" if QUICK else ""   # QUICK: one fold per protocol only
COMMON = f"--seeds {SEEDS} --epochs {EPOCHS} --workers 2 --out {WORK}/results --cache {WORK}/cache {FOLDS}"
print(COMMON)'''),
M("## 3.1 Timing check: one run\nOne model, one fold, one seed. Multiply the time it prints to estimate the full grid (see the table in 3.3)."),
C(r'''!python -m radarsplit.train --dataset soli --root "$SOLI_ROOT" --protocols loso --models cnn_avg \
    --seeds 0 --folds out_s2 --epochs {EPOCHS} --workers 2 --out {WORK}/timing --cache {WORK}/cache'''),
M("## 3.2 (Only when resuming) copy results from a previous run\nEdit the path to your previous notebook output, then run."),
C(r'''PREVIOUS = "/kaggle/input/YOUR-PREVIOUS-OUTPUT/results"   # <-- edit when resuming
if os.path.exists(PREVIOUS):
    !mkdir -p {WORK}/results && cp -rn {PREVIOUS}/. {WORK}/results/
    print("copied previous results")
else:
    print("nothing to copy (fine on a first run)")'''),
M("## 3.3 The experiment grid\n| Dataset / task | Pool | Protocols | Runs per model (folds × seeds) |\n|---|---|---|---|\n| Soli gestures | multi (10 users) | P1, P2, P4 | (5 + 5 + 10) × 3 = 60 |\n| Soli gestures | single user | P1, P2, P3 | (5 + 5 + 5) × 3 = 45 |\n| TinyRadar gestures | multi | P1, P2, P4 | (5 + 5 + people) × 3 |\n| TinyRadar presence | multi | P1, P2, P4 (+ `energy` baseline) | same |\n| TinyRadar both tasks | single user | P1, P2, P3 | (5 + 5 + sessions) × 3 |\n\nTip: if time is short, run the Soli multi-user cell first. It's the core result."),
C(r'''# Soli, 10 users: P1 vs P2 vs P4
!python -m radarsplit.train --dataset soli --root "$SOLI_ROOT" --pool multi \
    --protocols random_window random_recording loso --models {MODELS} {COMMON}'''),
C(r'''# Soli, one user over several sessions: P1 vs P2 vs P3
!python -m radarsplit.train --dataset soli --root "$SOLI_ROOT" --pool single \
    --protocols random_window random_recording cross_session --models {MODELS} {COMMON}'''),
C(r'''# TinyRadar gestures and presence (multi-user, then single-user)
for task, extra in [("gesture", ""), ("presence", "energy ")]:
    !python -m radarsplit.train --dataset tinyradar --root "$TINY_ROOT" --task {task} --pool multi \
        --protocols random_window random_recording loso --models {extra}{MODELS} {COMMON}
    !python -m radarsplit.train --dataset tinyradar --root "$TINY_ROOT" --task {task} --pool single \
        --protocols random_window random_recording cross_session --models {extra}{MODELS} {COMMON}'''),
M("## 3.4 Model cost and signal analysis\nThese don't need the GPU. They measure each model's size, compute and CPU latency, and how similar neighbouring windows are (the 'why' of leakage)."),
C(r'''!python -m radarsplit.efficiency --in-shape 16 4 32 32 --classes 11 --out {WORK}/results/efficiency_soli.json
!python -m radarsplit.efficiency --in-shape 3 2 32 64 --classes 11 --models cnn_avg cnn_tcn vit_tiny mobilenet --out {WORK}/results/efficiency_tinyradar.json'''),
M("## 3.5 Progress check\nCounts finished runs per dataset / protocol / model. Re-run any time."),
C(r'''from pathlib import Path
files = list(Path(f"{WORK}/results").rglob("*_seed*.json"))
if files:
    df = pd.DataFrame([f.relative_to(f"{WORK}/results").parts[:3] for f in files], columns=["data", "protocol", "model"])
    display(df.value_counts().unstack(fill_value=0))
else:
    print("no results yet")'''),
M(NOTES + r'''
**Record for your methods section:**
1. Total runs completed, and GPU type.
2. Time per run for the smallest and largest model.
3. Anything that failed or was skipped, and why.'''),
]

# =============================================================================
NB04 = [
M(r'''# Step 4: Read the results and write the conclusions

**Goal:** turn hundreds of result files into the tables, figures and findings for the paper, and understand what they mean.

**Before you start:** the `results/` folder from Step 3 must be in `WORK` (copy it from that notebook's output if this is a new session, as in Step 3.2).

**The research questions** (from the proposal):
- **RQ1:** How much does the split protocol inflate accuracy for radar gesture and presence recognition?
- **RQ2:** Do bigger or pretrained models inflate more (memorising people)?
- **RQ3:** Why does it happen? (window similarity)
- **RQ4:** How much does accuracy vary from person to person under LOSO?'''),
C(SETUP),
C(r'''RESULTS = f"{WORK}/results"
!python -m radarsplit.aggregate --results {RESULTS} --out {WORK}/report
summary = pd.read_csv(f"{WORK}/report/summary.csv")
infl = pd.read_csv(f"{WORK}/report/inflation.csv")
print(len(summary), "rows")'''),
M("## 4.1 Main table (RQ1): macro-F1 per model and protocol\nEach cell = mean ± std over seeds (each seed is first averaged over folds). Read **across a row**: same model, same data, only the split changes."),
C(r'''order = ["random_window", "random_recording", "cross_session", "loso"]
for key, g in summary.groupby(["dataset", "task", "pool"]):
    t = g.assign(cell=lambda d: (100 * d.macro_f1_mean).round(1).astype(str) + " ± " + (100 * d.macro_f1_std.fillna(0)).round(1).astype(str))
    t = t.pivot(index="model", columns="protocol", values="cell")[[p for p in order if p in set(g.protocol)]]
    print("\n==", " / ".join(key), "(macro-F1 %)"); display(t)'''),
M("## 4.2 Inflation (RQ1): how many points does each protocol add?\nInflation = protocol score − honest score. The honest score is LOSO for multi-user data, and cross-session for single-user data."),
C(r'''import glob
from IPython.display import Image
for f in sorted(glob.glob(f"{WORK}/report/inflation_*.png")):
    display(Image(f, width=600))
display(infl[infl.protocol != infl.honest_protocol].pivot_table(index=["dataset", "task", "pool", "model"],
        columns="protocol", values="inflation_points").round(1))'''),
M("## 4.3 Does model size matter? (RQ2)\nEach dot is one model. **x** = parameters (log scale), **y** = inflation (P1 − LOSO) in points. A rising trend would mean bigger models exploit leakage more."),
C(r'''import json
eff = {r["model"]: r for r in json.load(open(f"{RESULTS}/efficiency_soli.json"))} if os.path.exists(f"{RESULTS}/efficiency_soli.json") else {}
eff.setdefault("mobilenet_pre", eff.get("mobilenet", {}))
d = infl[(infl.dataset == "soli") & (infl.pool == "multi") & (infl.protocol == "random_window")].copy()
d["params"] = d.model.map(lambda m: eff.get(m, {}).get("params", np.nan))
if d.params.notna().any():
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(d.params, d.inflation_points)
    for _, r in d.iterrows(): ax.annotate(r.model, (r.params, r.inflation_points), fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("parameters"); ax.set_ylabel("inflation P1 - LOSO (points)")
    ax.set_title("Soli: model size vs inflation"); plt.show()
display(pd.DataFrame(eff).T[["params", "macs", "size_int8_kb_est", "cpu_latency_ms"]] if eff else "run Step 3.4 first")'''),
M("## 4.4 Pretrained vs. from scratch (RQ2)\nDoes ImageNet pre-training help *new* people (LOSO), or mainly the leaky protocols?"),
C(r'''mb = summary[summary.model.isin(["mobilenet", "mobilenet_pre"])]
if len(mb):
    display(mb.pivot_table(index=["dataset", "task", "pool", "protocol"], columns="model", values="macro_f1_mean").mul(100).round(1))
else:
    print("no MobileNet results")'''),
M("## 4.5 Person-to-person spread under LOSO (RQ4)\nEach box shows the test accuracy for each held-out person. A wide box means the model works well for some people and badly for others. An average hides this."),
C(r'''from pathlib import Path
rows = []
for f in Path(RESULTS).rglob("*_seed*.json"):
    r = json.loads(f.read_text())
    if r["protocol"] == "loso":
        for u, acc in r.get("per_user_test_accuracy", {}).items():
            rows.append(dict(data=f"{r['dataset']}-{r['task']}", model=r["model"], user=u, acc=acc))
pu = pd.DataFrame(rows)
if len(pu):
    for data, g in pu.groupby("data"):
        g.boxplot(column="acc", by="model", figsize=(8, 3.5), grid=False)
        plt.suptitle(""); plt.title(f"{data}: per-person LOSO accuracy"); plt.ylabel("accuracy"); plt.show()
        display(g.groupby("model").acc.describe()[["mean", "min", "max"]].round(3))'''),
M("## 4.6 Why it happens (RQ3)\nThe similarity analysis from Step 1, on the full data. Compare it with the inflation you found: does more overlap (higher similarity of neighbour windows) go together with more inflation?"),
C(r'''from radarsplit.analysis import similarity_profile
soli = get_data("soli")
sims = pd.DataFrame([similarity_profile(soli, 16, s, n_pairs=1000) for s in (1, 4, 8, 16)])
sims.round(3)'''),
M("## 4.7 Draft findings (auto-generated: check every number!)\nThis cell writes plain-English sentences from the tables. They're a **starting point**: verify each one against 4.1–4.6, and rewrite in your own words for the paper."),
C(r'''lines = []
for key, g in infl.groupby(["dataset", "task", "pool"]):
    honest = g.honest_protocol.iloc[0]
    for _, r in g[g.protocol == "random_window"].sort_values("inflation_points", ascending=False).iterrows():
        lines.append(f"- {'/'.join(key)}, {r.model}: {100*r.value:.1f}% macro-F1 with random windows vs "
                     f"{100*r.honest:.1f}% under {honest} (inflation {r.inflation_points:+.1f} points).")
print("\n".join(lines) if lines else "no results yet")'''),
M("## 4.8 Send me the results\nRun this, download `report.zip` from the output panel, and share `summary.md` (or the zip). Then we interpret it together before writing."),
C(r'''!cd {WORK} && zip -qr report.zip report && ls -la report.zip
print(open(f"{WORK}/report/summary.md").read()[:3000])'''),
M(NOTES + r'''
**Conclusions: answer with numbers.**
1. **RQ1:** Across datasets and models, how many points does P1 add over the honest protocol? And P2?
2. **RQ2:** Do bigger models inflate more? Does pre-training help under LOSO, or only under leaky splits?
3. **RQ3:** How do neighbour-window similarities compare with other-user similarities?
4. **RQ4:** What's the best and worst held-out person under LOSO?
5. **Presence (TinyRadar):** how does the simple `energy` baseline compare with the neural models under LOSO?
6. **One-sentence takeaway for the abstract:**'''),
]

for name, cells in [("00_setup_and_data", NB00), ("01_windows_and_splits", NB01), ("02_train_one_model", NB02),
                    ("03_run_experiments", NB03), ("04_results_and_conclusions", NB04)]:
    (HERE / f"{name}.ipynb").write_text(json.dumps(nb(cells), indent=1))
    print("wrote", name)
