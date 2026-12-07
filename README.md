# radar-split-bench
**How much does the evaluation protocol inflate radar gesture and presence recognition accuracy?**

Code for a controlled study: the *same* radar windows and models are evaluated under four split protocols, so any difference in accuracy comes from the split alone.

| Protocol | What is shared between train and test | Answers the question |
|---|---|---|
| **P1 `random_window`** | overlapping windows of the same recording, same users | none honestly (leaky) |
| **P2 `random_recording`** | same users (and sessions), but never the same recording | "works for people it was trained on?" |
| **P3 `cross_session`** | same single user, a new session | "works for this user on another day?" |
| **P4 `loso`** | nothing: test user never seen in training or validation | "works for a new person?" |

Every result file records a **leakage report**: shared users, sessions, recordings and time-overlapping windows between train and test.

> Note: Soli's official split file (`config/file_half.json` in deep-soli) puts all 10 users in both train and eval. The widely quoted 87% is therefore a P2-style (within-user) result.

## Datasets

| Dataset | Loader | Tasks | Pools |
|---|---|---|---|
| Google **Soli** (Wang et al., UIST 2016), 11 gestures, 32×32 Range-Doppler, 4 channels | `radarsplit/data/soli.py` | gesture | `multi`: 10 users (sessions 2,3,5,6,8,9,10,11,12,13); `single`: one user, sessions 0,1,4,7,14 |
| ETH **TinyRadar** (Scherer et al., IEEE IoT J. 2021), Acconeer A1, 11 gestures + NoHand + RandomGesture | `radarsplit/data/tinyradar.py` | gesture, presence (NoHand vs. hand) | `multi`: people p1..pN; `single`: person 0, sessions p0_1.. |

**Check the TinyRadar layout first.** The loader expects `p<person>/<Gesture>_1s.npy` arrays of shape `(instances, sweeps, range_points, sensors)`, the layout used by the TinyRadarNN preprocessing. Run `python scripts/inspect_data.py <folder>` on your download and compare. If it differs, only `_iter_files()` needs changing.

## Models

| Name | Description |
|---|---|
| `energy` | classical motion-energy threshold (presence only) |
| `cnn_avg` | small per-frame CNN, averaged over time |
| `cnn_tcn` | per-frame CNN + temporal conv net (TinyRadarNN-style) |
| `mobilenet` / `mobilenet_pre` | MobileNetV3-Small per frame, from scratch / ImageNet-pretrained |
| `vit_tiny` | factorised spatial→temporal transformer (ViViT-style), about 0.1–0.3 M parameters |

## Install and test

```bash
pip install -e ".[dev]"
pytest -q        # about 1 minute, uses synthetic data in the real file formats
```

## Run

```bash
# Soli, 10 users: P1 vs P2 vs P4
python -m radarsplit.train --dataset soli --root DATA/soli --pool multi \
    --protocols random_window random_recording loso \
    --models cnn_avg cnn_tcn vit_tiny mobilenet mobilenet_pre --seeds 0 1 2

# TinyRadar presence, including the classical baseline
python -m radarsplit.train --dataset tinyradar --root DATA/tinyradar --task presence \
    --protocols random_window random_recording loso --models energy cnn_avg cnn_tcn

# Tables + figures
python -m radarsplit.aggregate --results results --out report

# Model cost (params, MACs, INT8 size estimate, CPU latency)
python -m radarsplit.efficiency --in-shape 16 4 32 32 --classes 11

# Why leakage happens: similarity of neighbouring vs. other-user windows
python -m radarsplit.analysis --dataset soli --root DATA/soli --length 16 --strides 1 2 4 8 16
```

**New here? Start with the learning path:** `docs/LEARNING_GUIDE.md` and the step-by-step notebooks in `notebooks/learn/` (00 → 04). They explain every step, show the training loop openly, and end with questions to answer. `notebooks/kaggle_runner.ipynb` is the compact version for repeat runs.

**Results layout:** `results/<dataset-task-pool>/<protocol>/<model>/<fold>_seed<k>.json`, one file per run. Existing files are skipped, so interrupted runs resume where they stopped.

## Design rules (what this code guarantees)

- Train / validation / test are disjoint, and every window is used exactly once per fold (tested).
- The validation set follows the same protocol as the test set (for example, a different user under LOSO), and the checkpoint is chosen on validation only.
- The test set is evaluated exactly once, after training.
- Normalisation statistics come from training data only.
- Loss is cross-entropy on raw logits, with class weights. Metrics are accuracy, balanced accuracy, macro-F1 and the confusion matrix.
- Folds are identical across models and seeds. Seeds are fixed.

## Licence

MIT
