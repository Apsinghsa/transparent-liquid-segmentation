# Pick and Pour — project handoff

Runbook for the transparent-liquid pouring pipeline on the GPU server. The distributed CUT
launcher and the UNet fixes described here come from the server checkout.

Last updated 2026-12-07.

**The demo uses four RTX A4000s for CUT training.** The distributed launcher completed a
full calibration epoch in 69.45 seconds at global batch 32. Training resume and generator
reload passed verification (§13). The next step is to choose the epoch split for the 90-minute demo.

---

## 1. What this project is

Reproduction of the ICRA 2022 paper *Self-supervised Transparent Liquid Segmentation for Robotic Pouring*
(Narasimhan, Zhang, Eisner, Lin, Held).

Pipeline: colored liquid → GAN translation → synthetic clear liquid → UNet segmentation.

```
colored pours (trainA)  ──CUT train──►  CUT generator
trainA + clear pours (trainB)  ──CUT test──►  fakeB (synthetic clear liquid)
fakeB + background-subtraction masks  ──UNet train──►  segmentation model
test videos  ──UNet test──►  IoU + stacked result images
```

Paper: https://arxiv.org/abs/2203.01538 · Website: https://sites.google.com/view/transparentliquidpouring

---

## 2. Repos on disk

| Path | Origin | Commit |
|---|---|---|
| `transparent-liquid-segmentation/` | `Apsinghsa/transparent-liquid-segmentation` (fork of `gauthamnarayan/...`) | `d25fa79` (UNet output fixes and dependency lock) |

There is **no `upstream/` directory on disk** and no second checkout to compare against — only the
vendored copies inside the main repo exist, and they are what runs. They are trimmed forks of upstream.
Meaningful differences:

| File | Change |
|---|---|
| `Segment_Transparent_Objects/tools/test_demo.py` | writes `<DEMO_DIR>_cup_masks/<name>_cup_mask.png` instead of `../result/<name>_glass.png` |
| `Segment_Transparent_Objects/segmentron/**` | `from IPython import embed` commented out (~10 files) |
| `contrastive-unpaired-translation/test.py` | removed the `num_test` break (processes **all** images); saves `fake_B` to `<dataroot>/fakeB/<name>.png` |
| `contrastive-unpaired-translation/data/unaligned_dataset.py` | comment tweak only |
| both | deleted demo images, datasets/bibtex, dataset download scripts |

---

## 3. Hardware and tooling

| Item | GPU server |
|---|---|
| OS | Linux |
| CPU and memory | 48 cores, 123 GB RAM |
| GPUs | 4× NVIDIA RTX A4000, 16 GB each, sm_86 |
| NVIDIA driver | 595.99.02 |
| GPU occupancy at verification | All four idle (0% utilization, at most 41 MiB used per GPU) |
| Disk free at verification | 336 GB on `/home` |
| Python environment | `.venv`, Python 3.11.14, uv 0.10.7 |
| CUDA packages | torch 2.14.1+cu126, torchvision 0.29.1+cu126, NumPy 1.26.4 |

---

## 4. Locked decisions (user preferences)

1. **No conda.** Use `uv` to create the venv and manage Python.
2. **Python 3.11.**
3. **Pin `numpy<2`** (1.26.x) — keeps `np.int0` working, **no code edits**.
4. **Ignore the `get_height_from_mask` bug for now.** Do not fix it. It only affects the printed height %, not IoU.
5. **Do not train TransLab.** Its weights are unavailable and unnecessary (see §6.1).
6. **Never run `pip install -r requirements.txt`** — it cannot resolve on a modern stack (see §6.2).
7. **Never run `pip install -e Segment_Transparent_Objects`** — needs a C++/CUDA toolchain, not needed.
8. **Use `--display_id 0`** for CUT so visdom is never imported.
9. **90-minute demo cap.** Budget for CUT calibration and training, `fakeB` generation, UNet training, and testing.
10. Skip unused packages (`scikit-image`, `scikit-learn`, `PyWavelets`, `qudida`, `torchfile`, `matplotlib`, `tqdm`, `visdom`, `apex`). `scipy`, `PyYAML` and `protobuf` are **not** skipped — albumentations/tensorboardX pull them in as dependencies.

---

## 5. Dataset — verified facts

Extracted from `pouring_datasets_ICRA_2022.tar.xz`
into `data/datasets/`. Measured: **23,905 files, 1.85 GiB / 1.99 GB**.

### 5.1 Training videos

```
pouring_training_videos/
├─ opaque/            15 videos (video_0 … video_14)
│  ├─ video_N/             empty_cup_0..49.jpg    (50)   1280×720
│  │                       rgb_0..148.jpg         (147–149) 1280×720
│  └─ video_N_cup_masks/   empty_cup_*_cup_mask.png (50) 1280×720
│                          rgb_*_cup_mask.png      (~149)
└─ transparent/       15 videos, identical layout
```

| Split | Videos | Frames (`rgb_*`) | Empty frames |
|---|---|---|---|
| opaque | 15 | **2,231** | 750 |
| transparent | 15 | **2,237** | 750 |

Every `rgb_*.jpg` has a matching `rgb_*_cup_mask.png`; every video has
`<video>_cup_masks/empty_cup_0_cup_mask.png`, which is the only mask `prepare_dataset.py` reads.

### 5.2 Test videos

```
pouring_testset_videos/
├─ video_0/ 35 frames
├─ video_1/ 32 frames
├─ video_2/ 35 frames
└─ video_4/ 31 frames          (no video_3)
   ├─ rgb_N.jpg              150×300   ← already cropped to the cup
   ├─ rgb_N.json             labelme polygon, labels: _background_ / liquid_mask
   ├─ rgb_N_json/label.png   150×300 GT (+ img.png, label_viz.png, label_names.txt)
   └─ empty_cup_0_glass.png  1280×720 full-frame cup silhouette
```

133 test frames total. Every frame has both its `.json` and `rgb_N_json/label.png`.

### 5.3 Mask conventions (three different ones!)

| File | Values |
|---|---|
| `*_cup_mask.png` (TransLab output) | `0 / 127` |
| `rgb_N_json/label.png` (labelme GT) | `0 / 38` (class id) |
| in-script prediction `maskThresholded` | `0 / 255` |

All code tests only "nonzero?", so all three work. 127 is *not* a problem unless code assumes 255
(`mask/255`, `== 255`, `np.mean(mask)`). The GT's 38 is why the test script does `GTMask[GTMask>0]=255`.

---

## 6. Findings that shaped the plan

### 6.1 TransLab weights are gone — and not needed

The Drive folder `translab_bs8_model&log` now contains **only** `TransLab_resnet50_trans10k_boundary.txt`,
which is the training **log** (26 KB, ends with `Epoch 16 model saved in: workdirs/debug_bs8/16.pth`),
not weights. No `16.pth` on GitHub releases, no Hugging Face mirror, nothing.

**It doesn't matter:** the dataset archive ships the TransLab cup masks already computed
(`<video>_cup_masks/*.png`), so the cup-segmentation stage can be skipped entirely.

See the [desktop app guide](desktop_app/README.md) for live acquisition, GPU service setup, and replay.

### 6.2 `requirements.txt` is unusable on a modern stack

- `pkg_resources==0.0.0` — not a real release, pip errors immediately
- `dataclasses==0.8` — backport that shadows the stdlib
- `numpy==1.19.5` — no wheels past Python 3.9
- `torch==1.8.0+cu111` — lacks the RTX A4000 CUDA kernels

Treat it as a record of the 2022 environment, not an install spec.

### 6.3 `np.int0` — the one real breakage

Removed in NumPy 2.0. Three call sites, all on live code paths:

| File | Line |
|---|---|
| `scripts/utils.py` | 29 |
| `scripts/test_unet_transparent_pouring.py` | 85 |
| `scripts/test_unet_transparent_pouring.py` | 107 |

**Verified empirically:** running `prepare_dataset.py` under uv's default NumPy 2.12 fails in 0.8 s with
`AttributeError: module 'numpy' has no attribute 'int0'`. With `numpy<2` it works.

**Decision:** pin `numpy<2`, do not patch. (If moving to NumPy 2 later: change the three `np.int0` → `np.intp`.)

Other grep results (all harmless / unreachable):

| Pattern | Where | Status |
|---|---|---|
| `np.int` | `segmentron/models/backbones/hrnet.py:291` | dormant, `segmentron` never imported |
| `torch.load` `weights_only=True` | `Segment_Transparent_Objects/tools/train.py:104` | only `--resume`; TransLab not run |
| `F.sigmoid` deprecated | `scripts/unet/unet_model.py:51,78` | warning only, works |
| `torch.distributed.launch` | `tools/dist_train.sh` | not used |
| `visdom` | `util/visualizer.py:73` (inside `__init__`) | only when `display_id > 0` |
| `apex` | `models/cycle_gan_model.py:7` | default `--model` is `cut`, never imported |
| `scipy`/`skimage`/`tqdm`/`yaml` | — | imported by nothing in `scripts/` or CUT |
| `matplotlib` | `unet_model.py:11` | inside `show_filters()`, never called |

### 6.4 `get_height_from_mask` is wrong (deferred by user)

```python
x1 = box[:, 1].min()   # min y
x2 = box[:, 1].max()   # max y
y1 = box[:, 0].min()   # min x
y2 = box[:, 0].max()   # max x
return abs(y1 - y2)    # max x - min x  == WIDTH
```

Proof: a 100×300 rect returns `99`; a 300×100 rect returns `299`. It returns width, always.

So the printed `Predicted height of water column: X%` is `liquid_width_in_crop / cup_width_in_720p`.
For video_0 it reads 82→90 % across the pour while the true fill goes 10→60 %. It is insensitive to
fill level and can exceed 100 % (video_2 read 108 %).

**IoU is unaffected** — prediction and GT are both 150×300.
**Status: ignore for now (user decision). Do not fix.**

### 6.5 Test cup mask is in a different coordinate space

Test frames are 150×300 crops; `empty_cup_0_glass.png` is a 1280×720 full-frame silhouette.
Real inconsistency, but only feeds the broken height metric above. No action for now.

### 6.6 Empty liquid masks — audited, no poison

`prepare_dataset.py` does `liquid_mask = liquid_mask / liquid_mask.max()`.
If a frame has no liquid, `max()==0` → all-NaN → `cv2.imwrite` falls back to 8-bit.

**Verified in isolation:** an all-NaN float array written by `cv2.imwrite` reads back as **255 everywhere**
— i.e. "liquid fills the entire cup" as a training target.

The 2026-12-05 audit found **no all-255 poison** (all-zero masks are valid empties; see below). If a
future dataset does trigger the NaN case, guard before writing:

```python
if liquid_mask.max() == 0:
    continue          # skip frame; do NOT increment img_counter
```

(Skipping before `img_counter += 1` keeps `trainA` / `trainA_liquid_masks` index-aligned.)

Also noted: float masks are stored as `0/1` (not 0/255) because of the same imwrite fallback. Harmless —
`data_loader.py` does `maskImage[maskImage>0]=1` before use.

**Actual audit (2026-12-05):** 349 / 2,231 opaque masks read back **all-zero**, not all-255. They are
the pre-pour empty frames at the start of each video (green-pixel fraction ≈0.002–0.03, versus ≈0.065
for liquid frames). No mask had `mean > 200`. They are valid "no liquid" targets, so they were **left
in place**; the guard above was not applied. If you later prefer to drop empty frames, apply it and
re-run the opaque pass.

### 6.7 CUT is required; there are no pretrained weights

CUT = **Contrastive Unpaired Translation**, the GAN in `contrastive-unpaired-translation/`.
Not an action, not something being cut. It is stage one.

Why it is unavoidable: masks exist only for the **colored** liquid (background subtraction works on
green, not on clear water). CUT supplies the *appearance* of clear liquid while keeping the geometry
and mask of the colored pour. Without `fakeB`, the UNet has no training data.

"Self-supervised" here means **labels are generated by an algorithm**, not hand-drawn:
MOG2 background subtraction → liquid masks; CUT → clear appearance; UNet → trained on those pairs.
The only hand-drawn labels are the 133 labelme test frames, used for evaluation only.

Weights status:

| Model | Weights | Action |
|---|---|---|
| TransLab (cup masks) | missing, but outputs bundled | not needed |
| CUT generator | none exist | train from scratch (`init_type='normal'`) |
| UNet | none exist | train from scratch, 11 epochs |

---

## 7. Environment

The verified environment is at `.venv`. Use its `bin/python`
directly in the commands below. The server uses the cu126 PyTorch wheels for the RTX A4000.

Rebuild the venv only if needed. Run from `transparent-liquid-segmentation/`.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/bin/python numpy==1.26.4 albumentations==1.4.24 opencv-python-headless==4.11.0.86 tensorboardX==2.6.5 dominate==3.1.0 packaging pillow==13.0.0 imageio==2.38.2
uv pip check --python .venv/bin/python
```

Keep NumPy in the same dependency resolution as albumentations and OpenCV. The checked-in
`requirements.lock` records the original Windows environment. The Linux verification results are recorded in §13.

### 7.1 Verification ladder

| # | Check | Pass means |
|---|---|---|
| 1 | `.venv/bin/python -V` | 3.11.x |
| 2 | `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, device name and capability | torch 2.14.1+cu126, CUDA 12.6, `True`, RTX A4000, `(8, 6)` |
| 3 | 4096×4096 GPU `matmul` + `torch.cuda.synchronize()` | CUDA kernels run (0.077 s at verification) |
| 4 | `print(np.int0)` | `np.int0` is available |
| 5 | `cv2.createBackgroundSubtractorMOG2` | present |
| 6 | From `scripts/`, `import utils, unet, data_loader` | project modules load |
| 7 | From `contrastive-unpaired-translation/`, run `../.venv/bin/python train.py --help` and `../.venv/bin/python test.py --help` | both exit successfully |

### 7.2 Directories

No manual `mkdir` is needed after the 2026-12-05 fixes:

- `data/saved_models` — `train_unet` now creates `--save-dir` with `os.makedirs(..., exist_ok=True)`
- `results` — `test_unet` creates `--results-dir` and writes the stacked images there
- `checkpoints/` — created automatically by CUT (`util.mkdirs(expr_dir)`)

---

## 8. Data preparation

### 8.1 Commands (run from `scripts/`)

The prepared dataset is already on the GPU server. Run these commands only when rebuilding it.

```bash
../.venv/bin/python prepare_dataset.py --pouring-videos_dir ../data/datasets/pouring_training_videos/opaque/ --output-dir ../data/datasets/pouring_dataset/ --mode opaque

../.venv/bin/python prepare_dataset.py --pouring-videos_dir ../data/datasets/pouring_training_videos/transparent/ --output-dir ../data/datasets/pouring_dataset/ --mode transparent
```

### 8.2 Expected output

```
pouring_dataset/
├─ trainA/               2,231 files  rgb_0.jpg … rgb_2230.jpg      150×300
├─ trainA_liquid_masks/  2,231 files  liquid_mask_N.jpg
├─ trainA_cup_masks/     2,231 files  cup_mask_N.jpg                (never read downstream)
├─ trainB/               2,237 files  rgb_0.jpg … rgb_2236.jpg      150×300
└─ trainB_cup_masks/     2,237 files
```

Numbering is a **single global counter per mode**, so each folder is contiguous from 0.
`data_loader.py` depends on this (see §9.4).

### 8.3 Mandatory audit after prep

```python
import os, cv2, numpy as np
d = "../data/datasets/pouring_dataset/trainA_liquid_masks"
bad = []
for f in os.listdir(d):
    m = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
    if m is None or m.mean() > 200:
        bad.append(f)
print(len(os.listdir(d)), "masks,", len(bad), "suspicious:", bad[:20])
```

Also verify:

- `len(trainA) == 2231` and `rgb_2230.jpg` exists (no gaps)
- `len(trainB) == 2237`
- visually inspect 5–10 prepared pairs: cup centred, liquid mask matches the green region

If the audit finds unreadable or nearly all-white masks, check the source frames and preprocessing before training. Keep the valid all-zero pre-pour masks.

**Actual audit (2026-12-05):** all five counts exact (2,231 / 2,231 / 2,231 / 2,237 / 2,237), no gaps,
all index sets aligned, samples 300×150×3; 349 all-zero liquid masks, all legitimate pre-pour empties;
**zero** masks with `mean > 200`. Visual check of 7 pairs: masks match the green liquid. No guard applied.

---

## 9. Training plan

### 9.1 Training and inference stages

| Stage | Work |
|---|---|
| CUT train | 2,237 dataset samples per epoch before batching, using 152×300 inputs. Calibrate at batch 32 total (8 per GPU). |
| CUT test | Generates 2,231 distinct `fakeB` images from `trainA` |
| UNet train | 11 epochs on the 2,231 image and mask pairs at batch 4 |
| UNet test | 133 labeled frames, IoU, and stacked images |

### 9.2 Choose the CUT epoch budget

Use the measured four-GPU timings in §13 to choose `n_epochs` and `n_epochs_decay`. The two
verification epochs took 69.45 and 80.69 seconds, each including preview and checkpoint writes.
At those rates, 60 CUT epochs would take roughly 69–81 minutes. Budget the full demo for
`fakeB` generation, UNet training and testing, and leave time for slowdown. Set both epoch flags
explicitly because the defaults total 400 epochs.

### 9.3 CUT train and generate `fakeB`

Run from `contrastive-unpaired-translation/`. Set `N_EPOCHS` and `N_EPOCHS_DECAY` to the chosen
split and confirm all four A4000s are free. The launcher uses a global batch of 32 and
publishes resume state and a `latest` generator checkpoint after every epoch.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_SOCKET_IFNAME=lo \
  ../.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 train_distributed.py \
  --dataroot ../data/datasets/pouring_dataset --checkpoints_dir ../logs/cut --name pouring_CUT \
  --CUT_mode CUT --preprocess none --display_id 0 --batch_size 32 \
  --n_epochs "${N_EPOCHS:?Set the chosen constant-rate epochs}" \
  --n_epochs_decay "${N_EPOCHS_DECAY:?Set the chosen decay epochs}"
```

To resume, repeat the command with the same experiment name, GPU count, batch size, and learning-rate
schedule, and append `--continue_train`. Resume starts at the next epoch after the last saved one.

For `fakeB` generation, run from `contrastive-unpaired-translation/` and set `GPU_ID` to one
available GPU index from `nvidia-smi`. Use the trained experiment name in `--name`.

```bash
../.venv/bin/python test.py --dataroot ../data/datasets/pouring_dataset --checkpoints_dir ../logs/cut --name pouring_CUT --CUT_mode CUT --phase train --preprocess none --gpu_ids "${GPU_ID:?Set GPU_ID to the available GPU index}"
```

Saving every epoch ensures CUT test can load the final epoch through the `latest` checkpoint.
`--preprocess none` pads the input to a multiple of 4, giving 152×300.
Verify that all 2,231 `fakeB/rgb_*.png` files exist and inspect a sample for clear liquid and correct crops.
If the output still looks green, reassess the training budget before adding epochs.

### 9.4 UNet train and test

Run from `scripts/`. Use the selected GPU index and set `MODEL_PATH` to the UNet checkpoint
you want to evaluate.

```bash
CUDA_VISIBLE_DEVICES="${GPU_ID:?Set GPU_ID to the available GPU index}" ../.venv/bin/python train_unet_transparent_pouring.py --train-data-dir ../data/datasets/pouring_dataset --save-dir ../data/saved_models

CUDA_VISIBLE_DEVICES="${GPU_ID:?Set GPU_ID to the available GPU index}" ../.venv/bin/python test_unet_transparent_pouring.py --model-path "${MODEL_PATH:?Set MODEL_PATH to the UNet checkpoint}" --test-videos-path ../data/datasets/pouring_testset_videos --results-dir ../results
```

Constraints baked into the code:

- `train_unet` hardcodes `for epoch in range(11)` and `batch_size=4`, `num_workers=4`
- it saves only at epochs 0, 5, 10
- `data_loader.py` builds paths as `fakeB/rgb_<idx>.png` for `idx in range(len(trainA))`
  → `fakeB` must contain `rgb_0.png … rgb_2230.png`, contiguous
- `test_unet` writes stacked images to `--results-dir` (default `../results`) and creates it
- `--mode gpu` is the default; the `device` variable is only defined in that branch

---

## 10. Artifacts produced

| After | Artifact |
|---|---|
| CUT train | `contrastive-unpaired-translation/checkpoints/pouring_CUT/latest_net_G.pth`, `latest_net_D.pth`, `latest_net_F.pth`, `NNN_net_G.pth`, `train_opt.txt`, `web/index.html` |
| CUT test | `pouring_dataset/fakeB/rgb_0.png … rgb_2230.png` (2,231 synthetic clear images, 152×300) |
| UNet train | `data/saved_models/transparent_liquid_segmentation_unet_150x300_epoch_{0,5,10}_<timestamp>` |
| UNet test | `<results-dir>/stacked_results_<frame>.jpg` (RGB / prediction / GT), per-frame IoU, per-video average, global IoU. **Note:** filenames use only the frame index, so 133 test frames produce **71 unique files** (62 overwritten — cosmetic; IoU still prints for every frame). |

Success for the demo = `fakeB` visibly shows clear liquid, and the test prints a non-trivial IoU
plus readable stacked images. The demo has no numeric IoU threshold.

---

## 11. Gotchas

1. Quote absolute paths that contain spaces.
2. Run data preparation and UNet from `scripts/` and CUT from `contrastive-unpaired-translation/`.
3. Use `--display_id 0` during CUT training to skip the visdom import.
4. Check all four GPUs with `nvidia-smi` immediately before CUT training and use the distributed launcher in §9.3.
5. OpenCV may warn about falling back to 8-bit when writing float masks. The `F.sigmoid` deprecation warning during UNet training is also expected.
6. The prepared `trainA_cup_masks` and `trainB_cup_masks` folders are unused by training.

---

## 12. Next actions

1. Choose the CUT epoch split using the four-GPU measurements and the 90-minute demo budget. Allow time for `fakeB` generation, UNet training and testing.
2. Train CUT with the chosen split, generate `fakeB`, and inspect the generated images (§9.3).
3. Train and test UNet, then review the IoU and stacked result images (§9.4).
4. Report the demo results.

---

## 13. GPU server setup and CUT calibration

The transfer to the GPU server was byte-verified (24,181 files, 2.06 GB). It included the code and prepared dataset and excluded the Windows `.venv` and `pouring_datasets_ICRA_2022.tar.xz`.

Target counts were 2,231 `trainA` images, 2,231 `trainA_liquid_masks`, 2,237 `trainB` images, 2,237 `trainB_cup_masks`, and 133 test frames. The full preparation audit is in §8.3.

The Linux environment passed all seven checks from §7.1 using `.venv/bin/python`. CUDA detected four RTX A4000s, the 4096×4096 GPU matrix multiplication took 0.077 s, and `uv pip check` found 48 compatible packages.

### Calibrate CUT on four RTX A4000s

A short benchmark ran the existing CUT training steps in four synchronized PyTorch
DistributedDataParallel processes. Global batch 16 (4 per GPU) reached 37.9 samples/s over
192 samples. Global batch 32 (8 per GPU) reached 39.0 samples/s over 384 samples. The faster
result projects about 57 seconds per epoch before preview and checkpoint overhead. The
checkout's built-in `DataParallel` path timed out at batch 4 and raised CUDA indexing errors
at batches 8 and 16 during the retry.

On 2026-12-07, `contrastive-unpaired-translation/train_distributed.py`
ran on GPUs 0–3 with 8 samples per GPU. Each epoch completed 70 optimizer steps and processed
2,240 samples (2,237 dataset entries and 3 sampler padding entries). Timings include preview
and checkpoint writes.

| Run | Epoch time | Command wall time | Throughput | Peak PyTorch reserved MiB on GPUs 0–3 |
|---|---:|---:|---:|---|
| Full calibration epoch | 69.45 s | 76.72 s | 32.25 samples/s | 15,182 / 14,644 / 15,182 / 14,644 |
| Resume verification epoch | 80.69 s | 87.51 s | 27.76 samples/s | 15,378 / 14,840 / 15,378 / 14,840 |

The calibration preview was blurry and still green-tinted after one epoch. The resume run
loaded epoch 1 and finished epoch 2. All three optimizer step counts advanced from 70 to 140
and all three scheduler epochs advanced from 1 to 2. The existing `test.py` loaded the
exported epoch-2 generator and produced a 152×300 RGB `fakeB` on GPU 1. No CUDA errors occurred.

The verification used `--n_epochs 2 --n_epochs_decay 0 --stop_after_epoch 1` for calibration,
then the same schedule with `--continue_train --stop_after_epoch 2`.
Logs, checkpoints, and previews are in the GPU server checkout under `logs/cut-four-gpu-calibration-2026-12-07.YqpT3d/`.
