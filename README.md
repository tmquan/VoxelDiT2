# VoxelDiT2

VoxelDiT2 reconstructs electron microscopy (EM) on a **4 nm isotropic output
grid** without a separate encoder or decoder. [CPT](#continued-pretraining-cpt)
learns intensity reconstruction from raw images. [Joint fine-tuning](#joint-fine-tuning-sft)
adds instance foreground and soft distance-to-boundary predictions from the same
transformer. Training and inference use local files only.

## Code map

The [iso4nm package](voxeldit2/iso4nm) contains:

- `datasets/datamodule.py`: `CPTDataModule` owns split setup, manifests and distributed loaders.
- `datasets/lazy.py`, `datasets/targets.py` and `transforms/`: HDF5 crops, native targets, degradation and physical resampling.
- `models/`: transformer, voxel readouts and weights-only initialization.
- `modules/cpt.py`: `VoxelDiT2CPTModule` uses Lightning automatic optimization, `losses/` and `metrics/`.
- `callbacks/`: native checkpoints, run safety and TensorBoard panels.
- `inference/`: reverse flow and tiled prediction.

The config stays in [configs/](configs), and [tests/iso4nm/](tests/iso4nm)
mirrors the task. `from voxeldit2 import VoxelDiT2` remains the public model import.
`model(x, t, spacing)` preserves the `[B, 1, Z, Y, X]` cube shape. Use a scalar
time or one per sample (`[B]` or `[B, 1]`), and a shared ZYX spacing triple
or `[B, 3]` spacings in nanometres. With a joint model,
`image, logits = model(x, t, spacing, return_segmentation=True)` also returns
`[B, 2, Z, Y, X]` logits in foreground, medial order.

## Environment setup

Run the commands from the project root in Bash or Fish 4. `PYTHONPATH="$(pwd)"` makes
the local package available to each worker without an editable install.
Skip environment creation if `voxel` already exists.

```bash
conda create -y -n voxel python=3.15 pip hdf5 pkgconfig
conda activate voxel

python -m pip install uv==0.14.0
python -m uv pip install --python "$CONDA_PREFIX/bin/python" \
  --index https://download.pytorch.org/whl/cu134 torch==2.15.0+cu134
HDF5_DIR="$CONDA_PREFIX" python -m uv pip install --python "$CONDA_PREFIX/bin/python" \
  -r requirements.txt
```

Supply the [raw volumes](docs/DATASETS.md) under `data/` and the local
initializer at `weights/pixeldit2_h16_in256_ep600.ckpt`. See
[installation](INSTALLATION.md) for alternative paths and CPU tests.

## Continued pretraining (CPT)

For a persistent session, start `tmux new -s voxel-cpt` from the project root.
The [LightningCLI entry point](voxeldit2/train.py) takes `fit` or `validate`,
then `-c`/`--config` and dotted overrides such as `--data.batch_size=2`.
See [iso4nm_cpt.yaml](configs/iso4nm_cpt.yaml) for the `trainer`, `model` and
`data` settings. `seed_everything` sets both seeds; `model.crop` sets both grids.
Set `data.steps_per_epoch` to change both epoch length and validation frequency.
Run `python scripts/train.py fit --help` for options.

New fits start separately under `outputs/cpt_lightning/`. Old `.pt` files
are **inference only**. Training does not migrate them or resume from them.

### Check inputs without starting training

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
OMP_NUM_THREADS=2 \
PYTHONPATH="$(pwd)" \
python scripts/train.py fit -c configs/iso4nm_cpt.yaml --check
```

The check validates the local weights, checks split membership, samples a
usable training crop from every source and replays all fixed validation crops.
For the default run, confirm 18 training volumes, 7 validation volumes and
8 visible CUDA devices before continuing.

### Automatic sanity check

Fresh fits and resumes check the validation paths before the first optimizer
update. By default Lightning checks the first two validation groups
(`trainer.num_sanity_val_steps=2`): SNEMI3D and CREMI3D. Each worker runs one fixed
crop per group through both reconstruction paths with `model.val_diffusion_steps`
(default 1), plus a rotated native-input pass. This runs the model, unlike `--check`.

Sanity checks do not advance the step, save checkpoints or log TensorBoard
metrics. Scheduled validation still covers every group.

### Smoke test

This runs two updates on one GPU, forcing the rotation and eligible section
dropout paths. Choose an empty `--trainer.default_root_dir` for each fresh
fit. Do not extend this test into production: it has a two-step schedule.

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0" \
OMP_NUM_THREADS=2 \
PYTHONPATH="$(pwd)" \
python scripts/train.py fit -c configs/iso4nm_cpt.yaml \
  --trainer.max_steps=2 --trainer.default_root_dir=outputs/check \
  --model.rotation_every=1 --model.section_dropout=1
```

### Full CPT: 8 GPUs, 100,000 steps

Start a fresh run with the local initializer. The output directory must be
missing or empty. To continue a native run, use the [resume command](#checkpoints-and-resume).

`torchrun` starts one worker per GPU. Rank zero shows PyTorch Lightning's
`RichProgressBar` for training and validation. Keep stderr attached to the
terminal: `>> cpt_lightning.log` appends plain status lines to the log and leaves the
live display and errors in tmux. Omit the redirection to see both in tmux.

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=32 \
OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$(pwd)" \
torchrun --standalone --nproc-per-node=8 scripts/train.py fit \
  -c configs/iso4nm_cpt.yaml --trainer.devices=8 --trainer.strategy=ddp >> cpt_lightning.log
```

The bar shows the absolute step, current rank-zero loss, native MAE and
learning rate. Each Lightning epoch ends at the next validation boundary;
the validation bar counts dataset groups. The log and TensorBoard retain
the averages across workers. Redirecting both streams disables live updates.

Detach without stopping training with `Ctrl-b d`; reattach with `tmux attach -t voxel-cpt`.
For a single GPU, select `CUDA_VISIBLE_DEVICES="0"` and run
`python scripts/train.py fit -c configs/iso4nm_cpt.yaml` (defaults to one device).

The only supported isotropic crop sizes are **480³** (default) and **240³**.
For the smaller grid, add `--model.crop=240` to both the check and training commands
before any redirection. Use a separate run directory for each grid, and
resume with the original crop size.

[Defaults](configs/iso4nm_cpt.yaml): local PixelDiT2-H/16 weights, 16³-voxel
patches and 100,000 optimizer steps. Lightning uses `bf16-mixed` on CUDA
and `32-true` on CPU unless overridden. These are the supported
`--trainer.precision` settings. Physical resampling and scoring stay in FP32.
Global batch size is `data.batch_size` times the number of GPUs
(16 for 2 crops on each of 8 GPUs).

`data.workers` is **per GPU** (16 × 8 = 128 loader processes). Lightning reuses
them across epochs. Set `--data.workers=0` for synchronous loading without prefetch.
`OPENBLAS_NUM_THREADS=1` keeps each worker from starting large CPU thread pools.

On CUDA, workers read and decompress native uint8 HDF5 crops on the CPU. Each
rank uses a separate CUDA stream to prepare up to two batches ahead: tissue
screening, section masks, axis permutations, quarter-turns and flips. Retries
follow the same seeded draw order. Lightning normalizes the next batch in
FP32 on the GPU. No CuPy or cuCIM installation is needed.

Validation uses the same GPU screening and calibration. During a fit, each
rank caches up to 256 MiB of fixed validation crops and masks on its GPU.
Training crops are never cached across epochs. CPU training and `--check`
do not require CUDA.

Scheduled validation runs every 500 training steps and at the end. Both validation
and export default to **one reverse step and one measurement correction**.
`model.val_diffusion_steps` controls the number of model passes per validation volume.
The correction runs only after the last pass. Neither changes the training
length (`trainer.max_steps`), validation interval (`data.steps_per_epoch`) or training loss.

Each diffusion step uses the same transformer to refine 120³ → 240³ → 480³
(27,000 fine tokens) or 60³ → 120³ → 240³ (3,375 fine tokens). The 60³ and
120³ intermediate grids are padded to 64³ and 128³ respectively, then
trimmed back before upsampling.
Use `--model.ar=false --trainer.default_root_dir=outputs/single` for the single-scale baseline.
Custom attention heads need at least 8 channels per head, divisible by 4,
so the position encoding covers all three axes.
For nondefault paths, append `--data.data_root=/path/to/data --model.init=/path/to/model.ckpt`
to the check and each fresh training command before any redirection.
Use `--model.init=null` to request scratch training.

### Checkpoints and resume

- `last.ckpt` is for **resume**. Step 1, every `save_every` steps (default
1,000) and the final step save Lightning loop, model, AdamW, scheduler and
callback state, hyperparameters, world size and resolved input manifest.
- `best.ckpt` is for **inference or validation**. After each complete validation,
`ModelCheckpoint` saves weights if `val/mean_corrected_mae` improves, including between `last.ckpt`
saves. This is the equally weighted mean of the datasets' corrected MAEs on
synthetic degradation. Resume keeps the previous best, even if it is newer
than `last.ckpt`. Sanity checks and native-input consistency never select weights.

Both files live in `trainer.default_root_dir` (default `outputs/cpt_lightning`). Allow about 35 GB for
checkpoints including temporary files, plus room for TensorBoard logs. Only one
job can write a run directory at a time. Nonfinite loss, validation metrics,
weights or optimizer state stop the workers before replacing good checkpoints.

Resume explicitly with the original directory, GPU count, data and settings:

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=16 \
OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$(pwd)" \
torchrun --standalone --nproc-per-node=8 scripts/train.py fit \
  -c outputs/cpt_lightning/config.yaml --trainer.devices=8 --trainer.strategy=ddp \
  --trainer.reload_dataloaders_every_n_epochs=0 \
  --ckpt_path outputs/cpt_lightning/last.ckpt >> cpt_lightning.log
```

The reload override enables worker reuse with older saved configs. Changing
the worker count on resume keeps crop order fixed by optimizer step and rank.

Resume older runs with their saved config. To include both mouse and fly FIB-SEM
in a run that previously used only mouse, start a fresh fit with `configs/iso4nm_cpt.yaml`
and an empty directory such as `--trainer.default_root_dir=outputs/cpt_mouse_fly`.

The original initializer is not read on resume. Missing checkpoints, changed
model or sampling settings, world size, precision or clipping, incomplete AdamW
state and learning rates inconsistent with the saved schedule stop the run.
Resume requires a `last.ckpt` with precision and gradient-clipping metadata.
The saved config records the initial fit; `last.ckpt` records current progress.
If interrupted before the first completed save, start in a fresh directory.
To extend a run, use its `config.yaml` and add `--trainer.max_steps=200000`.
Raise `--trainer.max_epochs` too if you set an epoch limit. Beyond the original
schedule the learning rate stays at its final value.

### Standalone validation

Use the same model and data settings as the fitted run. This evaluates the
checkpoint without fitting, writing training logs or replacing checkpoints:

```bash
PYTHONPATH="$(pwd)" python scripts/train.py validate -c configs/iso4nm_cpt.yaml \
  --ckpt_path outputs/cpt_lightning/best.ckpt
```

## Joint fine-tuning (SFT)

[iso4nm_sft.yaml](configs/iso4nm_sft.yaml) is standalone. A fresh fit loads the
transformer and reconstruction readout from `outputs/cpt_lightning/best.ckpt`
before sanity validation. Only the two new readouts start from random weights.
The optimizer and schedule start at zero in `outputs/sft_lightning/`.
Defaults: 480³, batch 2 per GPU, peak LR `1e-5`, 500 warmup steps, 20,000 updates.
Use `--model.crop=240` for a smaller run. The output directory must be empty or absent.

Store the targets of the smaller labeled volumes once (`data.target_cache`; a
changed label file or target definition makes them stale and the fit says so).
Then check the pretrained weights and [label pairs](docs/DATASETS.md#sft-label-pairs)
without fitting, and launch from the project root:

```bash
conda activate voxel
PYTHONPATH="$(pwd)" python scripts/precompute_targets.py -c configs/iso4nm_sft.yaml
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$(pwd)" \
python scripts/train.py fit -c configs/iso4nm_sft.yaml --check

CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$(pwd)" \
torchrun --standalone --nproc-per-node=8 scripts/train.py fit \
  -c configs/iso4nm_sft.yaml --trainer.devices=8 --trainer.strategy=ddp >> sft_lightning.log
```

For a single GPU use `PYTHONPATH="$(pwd)" python scripts/train.py fit -c configs/iso4nm_sft.yaml`.
To **resume an interrupted eight-GPU SFT run**, use its saved config and `last.ckpt`:

```bash
CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$(pwd)" \
torchrun --standalone --nproc-per-node=8 scripts/train.py fit \
  -c outputs/sft_lightning/config.yaml --trainer.devices=8 --trainer.strategy=ddp \
  --ckpt_path outputs/sft_lightning/last.ckpt >> sft_lightning.log
```

Resume restores the SFT optimizer, schedule and ranking without reading CPT weights.
Do not use `--ckpt_path` to initialize a new SFT run. For standalone validation:

```bash
PYTHONPATH="$(pwd)" python scripts/train.py validate -c configs/iso4nm_sft.yaml \
  --ckpt_path outputs/sft_lightning/best.ckpt
```

Reconstruction trains on every crop. Paired crops use the degraded observation
at `t=1` without blending in clean EM. The two independent heads share the
finest 4 nm token features. Their sigmoid scores are averaged in FP32 over the
original **native label cells**, including fractional pitches. Labels are never
resampled into 4 nm supervision. Validation scores the first native-input
pass, not the synthetic reconstruction test.

`train/loss = reconstruction_loss + foreground_weight × foreground_loss + medial_weight × medial_loss
+ foreground_seam_weight × foreground_seam + medial_seam_weight × medial_seam`.
All weights are `model.*` options set in `configs/iso4nm_sft.yaml`. Set both
head weights to zero for a reconstruction-only control with the same data.
Each seam term is the mean squared step of a head's 4 nm score across the faces
of the 16-voxel patches, beyond the slope on either side. Native labels cannot
see those faces. For the first `model.segmentation_warmup` steps the heads learn
from the token features without sending them gradients, so the new readouts do
not disturb the pretrained reconstruction.
The foreground loss averages masked binary cross-entropy and soft Dice loss.
The medial loss uses Smooth L1 (`beta=0.1`). Each head averages over supported
crops across ranks; unlabeled crops and unsupported targets contribute no
segmentation loss. SFT selects `best.ckpt` by the lower **unweighted mean**
of the two validation losses, `val/mean_segmentation_loss`. Reconstruction
metrics remain available. Native labels cannot verify detail between sections.

## TensorBoard

Run `tensorboard --logdir outputs/sft_lightning` for SFT or
`tensorboard --logdir outputs/cpt_lightning` for CPT in the `voxel` environment. If you
changed `--trainer.default_root_dir`, use that directory instead. TensorBoard is
the default. A configured Lightning logger receives the scalar summaries;
only TensorBoard receives image panels. Use `--trainer.logger=false` to disable
event logging. Additional checkpoints must use separate filenames from
`best.ckpt` and `last.ckpt`. CPT requires its own atomic checkpoint I/O plugin.

- **Training** (first step, every 10 steps, epoch and checkpoint boundaries, and final step): `train/loss`,
`train/native_mae`, `train/seam` and `train/lr`. The reconstruction loss is
`mse_weight` × valid native MSE + `mae_weight` × valid native MAE + `reconstruction_seam_weight` ×
patch-boundary penalty (`model.*` options; defaults 1, 0.1 and 0.05), plus the weighted
rotation error on probe steps. `train/rotation_mae` averages only probes.
`train/section_dropout_fraction` is the fraction of crops with a synthetic gap.
- **Excluded targets**: `train/invalid_fraction` and `val/{dataset}/invalid_fraction`
count detected defects and all black native targets, not synthetic gaps.
- **Validation** (every 500 steps and final step): `val/{dataset}/{method}/{metric}`
reports `mae`, `psnr` and `ssim` after synthetic degradation. Compare `model`
(before correction) and `corrected` (the exported method) with `trilinear`
and `backprojection` (three interpolated residual updates followed by the
same final correction, without a model). Lower `val/mean_corrected_mae` is better.
- **Input consistency**: `val/{dataset}/native_input/mae` and `corrected_mae`
measure agreement before and after correction with no synthetic degradation.
`val/{dataset}/native_input/rotation_mae` compares the 4 nm prediction to an
inverse-rotated prediction before correction, cycling rotation planes by view.
Neither agreement nor equivariance proves that missing detail was recovered.
- **Images** (each epoch end, normally every 500 steps and at the final step):
`train/{dataset}/input_above_prediction` and `val/{dataset}/input_above_prediction`.
Each panel labels its central **XY, XZ, YZ** slices from left to right.
The matching `{stage}/{dataset}/legend` text card gives the sample step,
epoch-end step, row meanings and ZYX spacing in nanometres.

Training rows, top to bottom: noisy observation `x1`, actual model input
`x(t)` at the sampled diffusion time, single-pass denoised estimate, and
measured EM. Axes follow the training augmentation. Rank zero keeps only
the first crop's 2D slices for each dataset it sees that epoch. The estimate
comes from the original training pass before its update. `Synthetic gap` gives
the augmented axis and zero-based index of an intentionally withheld section.

Validation rows: degraded input `x1`, corrected denoised output and measured EM.
Metrics average eight fixed crops per dataset by default; images show the first
one. The FIB-SEM target is already on the 4 nm grid. Coarser measurements are
shown by nearest cell for comparison. If a crop has excluded targets, the extra **Valid
targets** row shows excluded regions in black. All validation passes use the
same diffusion step count. Sanity checks write no images. Step timing goes to
the status log, not TensorBoard.

### Segmentation images and scalars

After each SFT epoch, open **Images** for these paired train and validation tags:

- `{stage}/{dataset}/instance_foreground`: probability that a voxel lies inside an
  instance. White is one. Black is zero: background, membrane and the instance voxels
  that face a different label (scikit-image `find_boundaries` mode `inner`).
- `{stage}/{dataset}/soft_distance_to_boundary`: zero wherever the foreground is zero,
  one along the center line of each instance.

Rows are central **XY, XZ, YZ** planes. Columns compare measured EM, 4 nm prediction,
the native-grid mean used for loss and the native target. Pink marks excluded
targets, distinct from a valid zero. Native cells are repeated only for display.
The `segmentation_legend` text card explains the score scales and sample step.
Panels use a supported pair even when the first view is unlabeled or belongs
to another rank. Unpaired groups such as FIB-SEM get reconstruction panels only.

`foreground_loss`, `foreground_dice` (threshold 0.5), `medial_loss` and `medial_mae`
are logged under `train/`, `val/` and `val/{dataset}/` only where supported.
`train/reconstruction_loss` reports the reconstruction term separately in SFT.
The progress bar shows all-rank means, so its `loss` is the weighted sum of the
all-rank terms rather than one rank's value. During SFT it also shows
`foreground_loss` and `medial_loss` from the most recent step that drew a labeled crop.

## What is supervised

All arrays and pitch tuples are **ZYX**. The loader samples uint8 `main` HDF5
crops equally across SNEMI3D/Kasthuri, CREMI3D, MICrONS and FIB-SEM.
Within FIB-SEM, training chooses mouse cortex or fly fan-shaped body with equal
probability. Validation uses four fixed crops from each [held-out region](docs/DATASETS.md#fib-sem-splits).
Input files are read-only. Intensities
outside `.h5.norm.json` bounds are clipped; without a sidecar the range is
0–255. `--check` reports clipping on a center sample, not the whole volume.

At 4 nm spacing, 480³ covers 1,920 nm per axis: 64×320×320, 48×480×480,
48×240×240 or 480³ native cells respectively. The 240³ grid covers 960 nm per axis:
32×160×160, 24×240×240, 24×120×120 or 240³. Upsampling uses cell centres and physical pitches,
not ratios of rounded array sizes. Reduction averages whole blocks on aligned
integer grids and weights cells by physical overlap for fractional or shifted grids.

Training shuffles Z, Y and X together with their voxel spacings once per
batch. Within that grid, each group of 16 independent crops gets all **16
orientations** in random order: eight combinations of axis flips, each with
or without a 90° turn in an equal-spacing plane. The plane can be XY, XZ
or YZ after the shuffle. Smaller batches sample without replacement. If all
three pitches differ, only the eight flips preserve the shared grid.

The loader [checks for section defects](docs/DATASETS.md#section-defects)
before normalization. It rejects heavily damaged training crops and reorients
the validity mask with the image. Real gaps are seeded from valid neighbouring
sections for the model input only. They are not labels or constraints. A
degraded cell touching any invalid measurement is also excluded from correction.

Training and validation always exclude native target voxels at or below the
normalization floor from MAE and MSE, even isolated black pixels. Only the
remaining voxels count in the denominator. A partial gap does not discard
healthy tissue in the same section. Neither a black prediction nor a synthetic
gap in the input can hide an error against a valid target.

On anisotropic data we degrade a measured in-plane axis and add noise; some
batches keep the native pitch. With `model.section_dropout=0.1`, each eligible training
crop has a 10% chance of replacing one intact interior observation with the
average of its two neighbours. Its target remains intact. The model sees `t=1`
on that crop so the clean section cannot leak through the flow state. This
augmentation is never applied to validation or export.

Every `model.rotation_every=4` optimizer steps, each rank also rotates the first
crop's exact state 90° in XZ, YZ or XY, permuting the observed pitches but
keeping time, noise and gaps paired. The inverse-rotated prediction is a
no-gradient reference for the normal prediction. `model.rotation_weight=0.01` scales
their mean absolute difference on valid fine cells. Set it to zero to disable
the extra training pass. Validation measures rotation error separately.

The flow starts at the interpolated observation (`t=1`). Its clean endpoint
(`t=0`) averages back to the valid measurements. Whole-cell ratios use
repetition; fractional ratios use a correction computed from cell overlaps.
Shared cells can require values outside `[0,1]` in this internal coordinate.
It is not a fine-resolution label.

Training and every reverse step bound predicted intensities to `[0,1]` before
averaging or integration. The loss scores only fully covered, valid measured
cells; validation also excludes SSIM windows touching a defect.
A separate penalty discourages discontinuities in the correction across token boundaries.
For FIB-SEM, each crop is degraded to one of seven coarser acquisition grids
and scored directly against the original 4 nm measurements.

For reconstruction, average the model's prediction back onto the acquisition
grid, lift the difference from the observed samples onto the 4 nm grid and
add it to the prediction. This preserves within-cell detail on aligned grids
until clipping. Clipping and uint8 rounding can leave residual error.
In the synthetic test, only the **degraded** samples before interpolation
are used for correction. The undegraded native image is the scoring target.
Native-grid MAE, PSNR and SSIM cannot establish 4 nm axial resolving power
from 30–40 nm sections.

## Tiled reconstruction

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0" \
PYTHONPATH="$(pwd)" \
python -m voxeldit2.inference data/SNEMI3D/AC3_cc_inputs.h5 outputs/AC3_4nm.h5 \
  --checkpoint outputs/cpt_lightning/best.ckpt --steps 1
```

For files without pitch metadata, supply `--spacing Z Y X` in nm. Without
`--checkpoint`, inference prefers `outputs/cpt_lightning/best.ckpt` and falls
back to `outputs/cpt_lightning/last.ckpt`. Explicit `--checkpoint outputs/cpt/best.pt`
still works for old weights. Neither format needs the training datasets or EMA
initializer; 256³ checkpoints are rejected. For a nondefault validation sampler, pass the same
count to `--steps`. Export corrects the final estimate using only valid
normalized HDF5 samples. The checkpoint selects the tile size. With H/16
and AR, 480³ tiles advance 384 voxels; 240³ tiles advance 192. Where possible,
write boundaries move within the overlap to avoid splitting native cells.
The full output shape follows the source extent.
The new uint8 `main` dataset records output and input spacing, normalization
bounds, `diffusion_steps`, `measurement_consistency`, `section_masking`,
[source registration](docs/DATASETS.md#reconstruction-coordinates) and completion.
The final name appears only after the file closes;
existing destinations are never replaced. Use a filesystem supporting hard
links and enough space for uncompressed chunks and a safety margin (over
500 GiB for a full MICrONS stack).

To export all three aligned fields from a trained SFT checkpoint:

```bash
CUDA_VISIBLE_DEVICES="0" PYTHONPATH="$(pwd)" \
python -m voxeldit2.inference data/SNEMI3D/AC3_cc_inputs.h5 outputs/AC3_joint.h5 \
  --segmentation --checkpoint outputs/sft_lightning/best.ckpt
```

`--segmentation` defaults to `outputs/sft_lightning/best.ckpt`, then its `last.ckpt`.
It writes `main`, `foreground` and `medial` in one HDF5 file, using roughly three
times the space. Divide the two uint8 score maps by 255 to recover scores in
`[0,1]`. They come from `t=1` even in multistep inference; only `main` receives
measurement correction. These maps are not instance IDs or binary skeletons.

The architecture builds on *PixelDiT2: Representation-Grounded Pixel Diffusion
Transformers* (arXiv:2609.24919). The [source license](LICENSE) does not grant
rights to separately supplied datasets or weights. Preserve their terms and notices.