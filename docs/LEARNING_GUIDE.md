# Learning Guide: understand every step, then run it yourself

This guide is for you, the author. By the end you should be able to explain every number in the paper, and answer any reviewer question about how it was produced.

**The rule:** don't move to the next step until you can answer that step's questions in your own words.

---

## 1. The path

| Step | Notebook | What you do | What you learn | Time | GPU |
|---|---|---|---|---|---|
| 0 | `00_setup_and_data` | set up, load and *look at* the data | users, sessions, recordings, frames; why new people are hard | 15 min | no |
| 1 | `01_windows_and_splits` | cut windows, build the 4 splits, read leakage reports | where leakage comes from, before any training | 10 min | no |
| 2 | `02_train_one_model` | train one model yourself under P1 and LOSO | every line of a correct training loop; the gap with your own eyes | 20 min | yes |
| 3 | `03_run_experiments` | run the full grid in the background | how the real experiment is organised | hours | yes |
| 4 | `04_results_and_conclusions` | tables, figures, draft findings | how to read the results and answer the research questions | 30 min | no |

All notebooks are in `notebooks/learn/`. To practise **before** uploading the data, set `USE_SYNTHETIC = True` in the setup cell. The synthetic data uses the real file formats, so every cell works; only the numbers are meaningless.

---

## 2. Key ideas (a glossary)

| Term | Meaning in this project |
|---|---|
| **Frame** | One Range-Doppler image: how strong the echo is at each (distance, speed). Soli: 4 × 32 × 32. TinyRadar: 2 × 32 × 64. |
| **Recording** | One performance of one gesture by one person: a short sequence of frames. |
| **Session** | One sitting in which a person recorded gestures. One person can have several. |
| **Window** | `L` consecutive frames from one recording. This is what the model sees. A new window starts every `S` frames (the *stride*). If `S < L`, neighbouring windows overlap. |
| **Split / fold** | Which windows are used for training, validation (choosing the best epoch) and test (the final score). A *fold* is one such split. Cross-validation repeats this over several folds. |
| **Protocol** | The rule that makes the folds: P1 random windows, P2 random recordings, P3 leave one session out, P4 leave one subject (person) out = **LOSO**. |
| **Leakage** | Test data that isn't really new: overlapping windows, or the same person in training and test. It makes accuracy look better than it will be for a new user. |
| **Inflation** | Score under a leaky protocol minus the score under the honest one (LOSO, or cross-session for one person). Measured in percentage points. |
| **Macro-F1** | The F1 score per class, averaged equally over classes. Unlike plain accuracy, it doesn't hide bad performance on rare classes. |
| **Balanced accuracy** | The average recall per class. Used for the presence task, which is imbalanced (far more hand than no-hand samples). |
| **Seed** | The number that fixes the randomness (weight initialisation, shuffling). Three seeds show how stable a result is (± std). |
| **MACs** | Multiply-accumulate operations per inference: a hardware-independent measure of compute. |

---

## 3. The code, file by file

```
radarsplit/
  data/base.py        Recording, RecordingSet, WindowIndex, make_windows, slice_window
  data/soli.py        load_soli(): .h5 files -> recordings; user/session mapping
  data/tinyradar.py   load_tinyradar(): raw sweeps -> Range-Doppler frames; gesture & presence
  data/synthetic.py   fake data in the real formats (for practice and tests)
  splits.py           make_folds() for the 4 protocols; leakage_report()
  models/             cnn.py (cnn_avg, cnn_tcn), mobilenet.py, vit.py (vit_tiny)
  baselines.py        energy-threshold presence detector (no ML)
  train.py            run_one(): train/validate/test one fold; run_grid(): everything; CLI
  efficiency.py       params, MACs, INT8 size estimate, CPU latency
  aggregate.py        result JSONs -> summary tables, inflation table, figures
  analysis.py         window similarity (why leakage happens)
tests/test_pipeline.py  checks all of the above on synthetic data
```

### `data/base.py`: how data is held
- A dataset is a list of **`Recording`** objects: `frames` (T, C, H, W), `label`, `user`, `session`, `rec_id`.
- **`make_windows(rs, L, S)`** doesn't copy any data. It just lists (recording, start frame) pairs. That keeps memory small, and means every window remembers its user, session and recording, which the splits need.
- **`slice_window()`** cuts out one window when the model asks for it.
- **`RecordingSet.save/load`** caches preprocessed data as `.npz`, because TinyRadar preprocessing is slow.

### `data/soli.py`: Soli specifics
- File name `g_s_i.h5` = gesture, session, instance.
- Multi-user pool: sessions 2, 3, 5, 6, 8, 9, 10, 11, 12, 13 = 10 people, so `user = session`.
- Single-user pool: sessions 0, 1, 4, 7, 14 = one person, used for P3.
- Background (gesture 11) is excluded, because it has no person and so can't be used under LOSO.

### `data/tinyradar.py`: TinyRadar specifics
- `range_doppler()`: for every 32 sweeps (moving 16 at a time), remove the static background (subtract the mean), apply an FFT over time (giving Doppler, i.e. speed), take the magnitude and log, and average the range axis down to 64 bins. This is the same idea as your thesis's range-FFT and clutter-removal pipeline.
- `task="presence"`: NoHand = 0, every other class = 1.
- ⚠️ The folder layout is assumed from your thesis code. Check it with `scripts/inspect_data.py`.

### `splits.py`: the heart of the paper
- `make_folds(idx, protocol)` returns a list of `{train, val, test}` index arrays.
  - P1 and P2: K-fold (K = 5) over windows or recordings. Validation is drawn from the non-test part, in the same way.
  - P3 and P4: leave-one-out over sessions or users. **Validation is a different session or user**, so choosing the best epoch never sees the test person.
- `leakage_report()` counts what training and test share. It's saved with every result, so the paper can *prove* each protocol's leakage level.

### `train.py`: one run, done correctly
Read `run_one()` next to notebook 02. In order:
1. per-channel mean/std from **training** data only
2. build the model
3. `CrossEntropyLoss` (softmax over classes) on raw outputs, with class weights for imbalance
4. AdamW + cosine learning rate; each epoch: train, then validation macro-F1
5. keep the best-validation checkpoint; stop early if there's no improvement for 8 epochs
6. **test once**; save metrics, the confusion matrix, per-user accuracy, the leakage report, parameters and versions to JSON

`run_grid()` loops protocols → models → folds → seeds and **skips any run whose JSON already exists**. That's why a timed-out Kaggle session can just be restarted.

### `aggregate.py`: from files to findings
- Averages over folds first, then mean ± std across seeds.
- Inflation = protocol − honest protocol (LOSO for multi-user, cross-session for single-user).

### `analysis.py`: why
- Cosine similarity of window pairs: neighbours in the same recording, same person and gesture, other person and same gesture. If neighbours are near-identical, P1 can "cheat" by matching.

---

## 4. Thesis bug → where it is fixed

| Thesis problem | Fixed in |
|---|---|
| Softmax over the batch dimension | `models/vit.py` returns logits; `train.py` uses CrossEntropyLoss |
| Loss computed on 0/1 predictions (huge val loss) | `train.py`: loss only on logits during training; validation uses metrics |
| Training loss × batch size / number of batches | `train.py`: average per sample |
| Train and validation curves swapped | `train.py`: one dict per epoch with named keys |
| Single-user random split (leakage) | `splits.py`: four explicit protocols plus leakage reports |
| Test set never evaluated; best-over-epochs reported | `train.py`: checkpoint by validation, test once |
| Pruning undone by training | not used. Efficiency is reported honestly via `efficiency.py` |
| ~40M-parameter "tiny" ViT | `models/vit.py`: about 150k parameters |
| "Presence" = one gesture group vs. another | `tinyradar.py`: NoHand vs. hand |
| No seeds | `train.py`: `set_seed()`; 3 seeds per configuration |

---

## 5. Troubleshooting on Kaggle

| Problem | Fix |
|---|---|
| `git clone` fails | Easiest: upload `radar-split-bench.zip` as a Kaggle Dataset and add it as an input; the setup cell then uses it and skips GitHub. Otherwise check the repo URL / `GITHUB_TOKEN` secret |
| `SOLI_ROOT = None` or `TINY_ROOT = None` | The setup cell searches all of `/kaggle/input` automatically. None means the files weren't found in the expected layout: set the path by hand (copy it from the Data panel) and send me the output of `scripts/inspect_data.py` |
| TinyRadar layout differs | Send the output of `scripts/inspect_data.py`; only `_iter_files()` needs to change |
| Out of memory (RAM) | Use fewer Soli channels: edit `channels=(0,)` in `load_soli`, or `--batch-size 32` |
| CUDA out of memory | `--batch-size 32` |
| `mobilenet_pre` download fails | Turn **Internet** on in notebook settings |
| Session ended mid-grid | Re-run. Finished runs are skipped (copy old `results/` in first, Step 3.2) |
| Results look "too good" under LOSO | Check the leakage report in that JSON: `shared_users` must be 0 |

---

## 6. When you send results back

Send `report/summary.md` (or `report.zip`) and your notes from notebooks 02 and 04. We'll check the numbers together, decide what the main figure is, and then start writing.
