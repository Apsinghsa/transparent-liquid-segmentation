# Trial Training — December 6 Session Record

Historical record of the laptop trial. For the current GPU server setup and demo procedure, see [the handoff](HANDOFF.md).

---

## 1. Goal and scope

Build and demo a transparent-liquid segmentation pipeline:

```
trainA (colored pours) ─┐
                        ├─ CUT train ─► fakeB (synthetic clear pours) ─► UNet train ─► segmentation
trainB (clear pours) ───┘
```

CUT is a GAN that converts green/colored liquid into realistic clear liquid while preserving cup and pour geometry. Its output (`fakeB`) becomes the input for UNet training; the UNet predicts liquid masks, and the test compares them against ground truth with IoU.

| Item | Decision |
|---|---|
| Demo machine | RTX 3050 Laptop, 4 GB VRAM |
| Demo budget | ~1.5 h (90 min) total |
| Demo success bar | `fakeB` visibly shows clear liquid, the test prints a non-trivial IoU, stacked images are readable |
| Numeric IoU threshold | None for the demo |

`HANDOFF.md` is treated as the authoritative baseline. This session record preserves what was verified, corrected, or measured during the laptop trial.

---

## 2. Hardware and environment

### 2.1 Machine and toolchain

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| VRAM | 4096 MiB |
| Driver | 621.14 |
| Compute capability | (8, 6) |
| `cuda.is_available()` | **True** |
| `uv` | 0.13.7 |
| `git` | 2.56.0 |
| System Python | none |

### 2.2 Python environment

Created with:

```powershell
uv venv .venv --python 3.11
```

Result: **Python 3.11.18** in `.venv\Scripts\python.exe`.

Then exactly **two** installs:

```powershell
# 1) torch + torchvision, from PyTorch's CUDA wheel index
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2) everything else, from normal PyPI
uv pip install --python .venv\Scripts\python.exe "numpy<2" "albumentations<2" opencv-python-headless tensorboardX dominate packaging pillow imageio
```

`--python .venv\Scripts\python.exe` installs into the venv without activating it.

The split is deliberate: `--index-url` applies to the whole command, and the PyTorch CUDA index hosts only torch builds. Putting numpy/opencv in the same command would search that index for them too. The second command also resolves `numpy<2` together with albumentations and opencv, so the resolver cannot quietly pick numpy 2.x.

`requirements.lock` was written at the repo root with `uv pip freeze`.

### 2.3 Installed versions

| Package | Version |
|---|---|
| Python | 3.11.18 |
| torch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| numpy | 1.26.4 |
| albumentations | 1.4.24 |
| opencv-python-headless | 4.11.0.86 |
| scipy | 1.17.1 |
| tensorboardX | 2.6.5 |
| imageio | 2.38.2 |
| pydantic | 2.14.4 |
| dominate | 3.1.0 |

### 2.4 Verification

- `cuda.is_available()` → **True**
- Device → **NVIDIA GeForce RTX 3050 Laptop GPU**, capability **(8, 6)**
- 4096×4096 CUDA matmul + `synchronize()` → **0.141 s**
- `np.int0` → exists (deprecation warning only)
- `cv2.createBackgroundSubtractorMOG2` → present
- `import utils, unet, data_loader` from `scripts/` → OK
- CUT `train.py --help` and `test.py --help` → OK (no visdom import)
- `uv pip check` → all 29 packages compatible

### 2.5 Environment notes

- `numpy` was briefly 2.4.6 after the torch install, then the second resolve downgraded it to **1.26.4** — the intended effect of resolving it alongside albumentations/opencv.
- `scipy`, `PyYAML`, and `protobuf` arrived as dependencies of albumentations/tensorboardX despite being on the skip list. They are required, not extra.
- The "albumentations 2.0.8 available" warning is expected because the install pins `<2`.

---

## 3. Repository layout and artifacts

### 3.1 What already exists

- `transparent-liquid-segmentation/` is a git repo (commit `692a59a`, branch `main`); the project root is not a git repo.
- At the start, `.venv`, `pouring_dataset/`, `data/saved_models/`, `results/`, and CUT `checkpoints/` did not exist.
- The dataset is already extracted and matches the handoff:
  - **2,231** opaque training frames
  - **2,237** transparent training frames
  - **133** test frames (35 / 32 / 35 / 31)
  - All masks present
- Both raw dataset folders are present: `pouring_training_videos/`, `pouring_testset_videos/`.
- Only vendored code exists: `Segment_Transparent_Objects/` and `contrastive-unpaired-translation/`. There is no `upstream/` directory; the vendored copies are what runs.

### 3.2 What must be added

| Thing | How | Why |
|---|---|---|
| `.venv/` (inside `transparent-liquid-segmentation/`) | `uv venv .venv --python 3.11` + the two installs | Python + torch; already git-ignored (line 121) |
| `data/saved_models/` | Created by the code fix in §5.1; manual `mkdir` no longer required | `train_unet` saves checkpoints there |
| `results/` | Created by `test_unet` via `--results-dir`; optional manual `mkdir` | Stacked output images; the code fix in §5.2 makes the flag authoritative |
| `requirements.lock` | `uv pip freeze` | Record of what actually installed |

No other code edits, packages, or footage were needed for the demo.

### 3.3 What each stage generates

| Stage | Output | Count |
|---|---|---|
| `prepare_dataset --mode opaque` | `pouring_dataset/trainA/`, `trainA_liquid_masks/`, `trainA_cup_masks/` | 2,231 each |
| `prepare_dataset --mode transparent` | `pouring_dataset/trainB/`, `trainB_cup_masks/` | 2,237 each |
| CUT train | `contrastive-unpaired-translation/checkpoints/pouring_CUT/` → `latest_net_G/D/F.pth`, `NNN_net_G.pth`, `opt.txt`, `web/index.html` | every 2 epochs + latest |
| CUT test | `pouring_dataset/fakeB/rgb_0.png … rgb_2230.png` (152×300) | 2,231 |
| CUT test (side effect) | `contrastive-unpaired-translation/results/pouring_CUT/train_latest/index.html` | 1 page |
| UNet train | `data/saved_models/…epoch_{0,5,10}_<timestamp>` | 3 checkpoints |
| UNet train (side effect) | `scripts/logs/train/` tensorboardX events | — |
| UNet test | `results/stacked_results_<idx>.jpg` + console IoU | **71 unique files, not 133** (see §4.3.2 and §5.4) |

### 3.4 Ignored artifacts

`checkpoints/`, `results/`, `data/`, `logs/`, `*.jpg`, `*.png` are all git-ignored (the CUT folder has its own `.gitignore`), so none of this dirties the repo.

---

## 4. Handoff verification and corrections

### 4.1 Confirmed baseline (as found before the fixes in §5)

The handoff was checked against disk and code. Confirmed:

| Check | Result |
|---|---|
| Repo commit `692a59a`, branch `main` | ✓ |
| Training counts 2,231 / 2,237, empty frames 750 / 750 | ✓ |
| Test counts 35 / 32 / 35 / 31 = 133 | ✓ |
| Three `np.int0` sites (`utils.py:29`, `test_unet:85,107`) | ✓ |
| `get_height_from_mask` returns width (`abs(y1-y2)` at line 91) | ✓ |
| `prepare_dataset` divides by `max()` with no zero guard | ✓ |
| `train_unet`: `range(11)`, batch 4, workers 4, saves 0/5/10, no `makedirs` | ✓ |
| `data_loader` reads `fakeB/rgb_<idx>.png` for `len(trainA)` | ✓ |
| `test_unet` hardcodes `../results` at line 214 | ✓ |
| CUT `test.py`: `num_test` break removed, saves `fakeB/<name>.png` | ✓ |
| CUT defaults 200 + 200 epochs; `display_id` None unless set | ✓ |
| `requirements.txt` pins are unusable on a modern stack | ✓ |
| `.venv` and `data/` already ignored | ✓ |

### 4.2 Accepted but not re-verified

- TransLab weights are still absent.
- An all-NaN mask would write back as 255.
- Per-epoch timings (later measured: see §7).

The first two are cheap to confirm during data prep; the third was settled by the calibration run.

### 4.3 Corrections and additions

1. **`upstream/` is not on disk.** Only the vendored `Segment_Transparent_Objects/` and `contrastive-unpaired-translation/` exist. No action.
2. **Stacked results collide across videos.** `test_unet` line 214 named files only by frame index (`rgb_30` → `30`). The test sets are evens 28–98 (video_0/4) and odds 31–99 (video_1/2), so 133 frames produce **71 unique files**; 62 are overwritten in arbitrary `os.listdir` order. IoU still prints for every frame. A one-line fix is possible; it was left open (§5.4).
3. **`mkdir ..\data\saved_models, ..\results` only works from `scripts/`.** From the repo root it creates `Pick and Pour/data/saved_models` and `Pick and Pour/results`, which the scripts never read. Run it from `scripts/` or use absolute paths. (The save-directory issue was later fixed in code: §5.1.)
4. **CUT test also writes its own HTML page** under `contrastive-unpaired-translation/results/pouring_CUT/train_latest/`; the handoff's artifact list omits it.
5. **The tarball is 1.68 GiB (1,806,305,504 bytes), not 1.75 GB.** Still safe to delete after the extraction check.
6. **Minor:** `prepare_dataset` sorts video directories lexicographically (`video_10` before `video_2`), but the counter stays contiguous, so downstream is unaffected.

---

## 5. Code fixes applied

### 5.1 `train_unet` now creates its save directory

The original save block:

```python
if(epoch%5 == 0):
    torch.save(model.state_dict(), os.path.join(args.save_dir,
        "transparent_liquid_segmentation_unet_150x300_epoch_"
        + str(epoch) + time.strftime("_%Y%m%d_%H_%M_%S")))
```

`torch.save` creates a file, not the folder that file lives in. If `args.save_dir` (`../data/saved_models`) did not exist, the save failed with file-not-found. Epoch `0` is the first epoch and `0 % 5 == 0`, so the first save happens at the **end of epoch 0** — after the training work was done; without the folder, that epoch was lost and the run stopped.

Fix, at the top of `main(args)`:

```python
def main(args):

    os.makedirs(args.save_dir, exist_ok=True)

    # train_dir = "../data/datasets/pouring_dataset/"
```

So `--save-dir ../data/saved_models` is created if missing; no manual `mkdir` and no failure at the end of epoch 0.

### 5.2 `test_unet` now honors `--results-dir`

The original write path:

```python
# line 214, inside test_model(): writes every stacked image
cv2.imwrite(os.path.join("../results", "stacked_results_" + ... + ".jpg"), stacked_img)
```

The directory creation:

```python
# lines 223-224, inside run_all_test_videos(): creates the --results-dir folder
if not os.path.exists(os.path.abspath(args.results_dir)):
    os.makedirs(os.path.abspath(args.results_dir))
```

So `--results-dir` **created** the directory you named (default `../results`), but line 214 **ignored** the flag and always wrote to the literal string `../results`. That path is relative to the **current working directory**, not the script:

| You run from | `../results` means |
|---|---|
| `transparent-liquid-segmentation/scripts/` | `transparent-liquid-segmentation/results` |
| `transparent-liquid-segmentation/` | `Pick and Pour/results` |

Passing some other directory (e.g. `--results-dir D:\out`) created `D:\out`, but line 214 still wrote to `../results` relative to the launch directory. If that folder did not exist, `cv2.imwrite` returned **False silently** — no crash, but no stacked images; the IoU numbers still printed.

Fix:

```diff
-        cv2.imwrite(os.path.join("../results", "stacked_results_" + ... + ".jpg"), stacked_img)
+        cv2.imwrite(os.path.join(args.results_dir, "stacked_results_" + ... + ".jpg"), stacked_img)
```

`run_all_test_videos()` already creates `--results-dir`, so stacked images now go where the flag points (default `../results`), regardless of cwd.

### 5.3 Handoff updates

`HANDOFF.md` was updated in the four places that asserted the old behaviour: §7.2 (no manual `mkdir`), §9.4 (`--results-dir` is honored), §10 (artifact path), and §12 step 2.

### 5.4 Known issue intentionally left open

The **stacked-image filename collision** (133 frames → 71 files) was not fixed. It is cosmetic for the demo: training, inference, and per-frame IoU are unaffected; only the image files overwrite each other. A one-line fix (include the video or frame source in the filename) remains an open item.

---

## 6. Data preparation

### 6.1 Results

Both passes exited 0.

| Folder | Files | Expected | Gaps |
|---|---:|---:|---|
| `trainA` | 2,231 | 2,231 | none |
| `trainA_liquid_masks` | 2,231 | 2,231 | none |
| `trainA_cup_masks` | 2,231 | 2,231 | none |
| `trainB` | 2,237 | 2,237 | none |
| `trainB_cup_masks` | 2,237 | 2,237 | none |

All indices are contiguous from `0`, every folder is aligned, and the prepared images are `300×150×3` (width 150, height 300).

### 6.2 Mask audit — the one real finding

- **349 / 2,231** opaque liquid masks read back **all-zero**.
- They are **not** the all-255 poison the handoff warned about: the maximum values across all masks are only `0`, `1`, `2`, and **no mask has `mean > 200`**.
- The zero masks are the **pre-pour empty frames** at the start of each video. Their green-pixel fraction is ≈0.002–0.03, versus ≈0.065 for frames with liquid.
- Visual check of 7 prepared pairs: empty cup → black mask; green liquid → white mask matching the liquid region and the pour stream.

**Decision:** the zero masks were **kept**; the `continue` guard was **not** applied. An all-zero mask is a valid "no liquid" target, and dropping them would remove 349 frames from `trainA` (down to 1,882) for no real benefit. If strict handoff behaviour is ever wanted, the guard can be applied and the opaque pass re-run.

### 6.3 Frame-range correction

The training videos run `rgb_0..148` per video, **not** `rgb_30..179` as the handoff previously said. `HANDOFF.md` was updated with this and with the actual counts and the 349-mask explanation.

---

## 7. CUT calibration and epoch budget

### 7.1 What the calibration epoch is

A one-epoch "stopwatch" run of CUT — not real training. It measures the real minutes/epoch on this machine and proves the stack runs before committing the demo budget.

The trial used one epoch at batch 1. CUT pairs unaligned images from both domains and uses the larger domain size, giving 2,237 iterations with the prepared dataset.

The calibration also confirms on this exact machine that:

- CUT imports and starts without visdom
- `pouring_dataset` is readable
- the 4 GB GPU can hold the model at batch 1 without spilling into shared memory
- `--preprocess none` pads 150×300 to 152×300 and training proceeds

### 7.2 Calibration command

Run from `transparent-liquid-segmentation/`:

```powershell
cd contrastive-unpaired-translation
..\.venv\Scripts\python.exe train.py --dataroot ../data/datasets/pouring_dataset/ --name pouring_CUT --CUT_mode CUT --preprocess none --display_id 0 --n_epochs 1 --n_epochs_decay 0 --gpu_ids 0
```

It stops after that single epoch; the epoch timer / `nvidia-smi` gives the wall-clock minutes.

### 7.3 Measured result

| | |
|---|---|
| Epoch time | **894 s = 14.9 min** |
| Iterations | 2,237 |
| Per iteration | ~0.40 s |
| Checkpoint saved | **none** (`save_latest_freq 5000`, `save_epoch_freq 5`) |
| Preview | `checkpoints/pouring_CUT/web/images/epoch001_fake_B.png` |

The one-epoch preview already looked **clear-ish rather than green** — a good sign, but a single sample. The real check is the full `fakeB` set after training.

One epoch is far too short to produce usable clear-liquid images; the checkpoint (had one been written) would be effectively throwaway. The calibration is a timing and smoke test, nothing more.

Because no `.pth` was written, the calibration **cannot be continued**; the full run starts fresh.

---

## Appendix: key numbers at a glance

| Metric | Value |
|---|---|
| Opaque training frames | 2,231 |
| Transparent training frames | 2,237 |
| Empty frames (opaque / transparent) | 750 / 750 |
| Test frames | 133 (35 / 32 / 35 / 31) |
| Zero liquid masks kept | 349 |
| CUT calibration time | 894 s (14.9 min) |
| CUT per-iteration | ~0.40 s |
| Demo cap | 90 min |
| GPU | RTX 3050 Laptop, 4 GB, capability (8, 6) |
| CUDA matmul check | 4096×4096, 0.141 s |
| Unique stacked outputs | 71 of 133 (collision open) |
