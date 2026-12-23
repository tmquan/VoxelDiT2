# VoxelDiT2

Self-supervised electron microscopy (EM) reconstruction on a **4 nm isotropic
output grid**. One 3D diffusion transformer predicts voxel intensity corrections.
There is no separate encoder, decoder or segmentation head. Training and
inference use local files only. See [installation](INSTALLATION.md) for
dependencies, [data](docs/DATASETS.md) and initialization weights.

## Code map

The [iso4nm package](voxeldit2/iso4nm) contains:

- `datasets/` and `transforms/`: lazy HDF5 crops, degradation and physical resampling.
- `models/`: transformer layers, network and PixelDiT2 weight import.
- `modules/cpt.py`, `losses/` and `metrics/`: distributed training, flow loss and native-grid evaluation.
- `callbacks/tensorboard.py` and `inference/`: event logging, reverse flow and tiled prediction.

The config stays in [configs/](configs), and [tests/iso4nm/](tests/iso4nm)
mirrors the task. `from voxeldit2 import VoxelDiT2` remains the public model import.
`model(x, t, spacing)` preserves the `[B, 1, Z, Y, X]` cube shape. Use a scalar
time or one per sample (`[B]` or `[B, 1]`), and a shared ZYX spacing triple
or `[B, 3]` spacings in nanometres.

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
The script takes a YAML path with `--config`. The examples use
[iso4nm_cpt.yaml](configs/iso4nm_cpt.yaml).

### Check inputs without starting training

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
OMP_NUM_THREADS=2 \
PYTHONPATH="$(pwd)" \
python scripts/train.py --config configs/iso4nm_cpt.yaml --check
```

The check validates the local weights, checks split membership, samples a
usable training crop from every source and replays all fixed validation crops.
For the default run, confirm 16 training volumes, 4 validation volumes and
8 visible CUDA devices before continuing.

### Automatic sanity check

On fresh starts and resumes, Lightning shows **Sanity Checking** before the
first optimizer update. By default it checks the first two validation groups
(`num_sanity_val_steps=2`): SNEMI3D and CREMI3D. Each worker runs one fixed
crop per group through both reconstruction paths with `val_diffusion_steps`
(default 35). This runs the model, unlike `--check`.

Sanity checks do not advance the step, save checkpoints or log TensorBoard
metrics. Scheduled validation still covers every group.

### Optional smoke test: 1 GPU, 2 training steps

This runs training, validation and checkpointing in a separate directory.
Use a fresh `output` path if `outputs/check` already contains a checkpoint.

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0" \
OMP_NUM_THREADS=2 \
PYTHONPATH="$(pwd)" \
python scripts/train.py --config configs/iso4nm_cpt.yaml \
  steps=2 val_diffusion_steps=1 output=outputs/check
```

### Full CPT: 8 GPUs, 100,000 steps

Use the same command to start or resume. `--resume` loads `outputs/cpt/last.pt`
if present. A missing or empty output directory starts at step 1 with the
configured initializer. A nonempty directory without a checkpoint stops the run.

`torchrun` starts one worker per GPU. Rank zero shows PyTorch Lightning's
`RichProgressBar` for training and validation. Keep stderr attached to the
terminal: `>> cpt.log` appends plain status lines to the log and leaves the
live display and errors in tmux. Omit the redirection to see both in tmux.

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=2 \
PYTHONPATH="$(pwd)" \
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/iso4nm_cpt.yaml --resume >> cpt.log
```

The bar shows the absolute step, current rank-zero loss, native MAE and
learning rate. Each Lightning epoch ends at the next validation boundary;
the validation bar counts dataset groups. The log and TensorBoard retain
the averages across workers. Redirecting both streams disables live updates.

Detach without stopping training with `Ctrl-b d`; reattach with `tmux attach -t voxel-cpt`.
For a single GPU, select `CUDA_VISIBLE_DEVICES="0"` and replace
`torchrun --standalone --nproc-per-node=8` with `python`.

The only supported isotropic crop sizes are **480³** (default) and **240³**.
For the smaller grid, add `crop=240` to both the check and training commands
before any redirection. Use a separate run directory for each grid, and
resume with the original crop size.

[Defaults](configs/iso4nm_cpt.yaml): local PixelDiT2-H/16 weights, 16³-voxel
patches, BF16 mixed precision and 100,000 optimizer steps. Global batch size
is `batch_size` times the number of GPUs (128 for 16 crops on each of 8 GPUs).

Scheduled validation runs every 500 training steps and at the end. Each validation
volume uses **35 reverse diffusion steps** (`val_diffusion_steps=35`).
Changing `val_diffusion_steps` can affect validation time and scores. It
does not change the training length (`steps`) or validation interval (`eval_every`).

Each diffusion step uses the same transformer to refine 120³ → 240³ → 480³
(27,000 fine tokens) or 60³ → 120³ → 240³ (3,375 fine tokens). The 60³ and
120³ intermediate grids are padded to 64³ and 128³ respectively, then
trimmed back before upsampling.
Use `model.ar=false output=outputs/single` for the single-scale baseline.
Custom attention heads need at least 8 channels per head, divisible by 4,
so the position encoding covers all three axes.
For nondefault paths, append `data_root=/path/to/data init=/path/to/model.ckpt`
to the check and each fresh training command before any redirection.
Only the literal `init=null` override requests scratch training.

### Checkpoints and resume

The first step, every 1,000 steps and the final step save `<output>/last.pt`
(default: `outputs/cpt/last.pt`).
Allow ~24 GB for two snapshots. The checkpoint contains model and optimizer
state, step, original learning-rate schedule, config, GPU count and resolved
input manifest. Only one job can write a run directory at a time. Nonfinite
loss, validation metrics, weights or optimizer state stop the workers before
the last good checkpoint is replaced.

The first loss is printed **before** the first save. Wait for
`Saved outputs/cpt/last.pt at step 1` in `cpt.log` before stopping. `last.pt.tmp` is
not a checkpoint. If the first save was interrupted and the directory still
contains the matching `config.yaml` but no `last.pt`, repeat the command
**without** `--resume` to restart at step 1. This cannot overwrite `last.pt`.

Resume with the original `output=...`, GPU count, data and training settings.
The trainer rejects a different `val_diffusion_steps` to keep TensorBoard
curves comparable. The original initializer is not needed to load a checkpoint.
Use a new `output=...` for different settings. Checkpoints from
before configurable validation require `val_diffusion_steps=1` to resume.
Resume checks the data manifest and restores the AdamW history for every
parameter before changing `config.yaml` or writing TensorBoard events. Missing
moments or step counters that disagree with the checkpoint stop the run.
Inference needs neither a manifest nor optimizer history, but the architecture
and weights must be compatible and the saved crop must be 240³ or 480³.
Legacy 256³ checkpoints are rejected.

To extend a run, add `steps=200000` to the resume command. The original
initializer is retained as metadata and the original learning-rate curve is
preserved. Beyond its end, training holds the final rate.

## TensorBoard

Run `tensorboard --logdir outputs/cpt` in the `voxel` environment. If you
changed `output=...`, use that directory instead. Rank zero writes:

- **Training** (first step, every 10 steps and final step): `train/loss`,
  `train/native_mae`, `train/seam` and `train/lr`. The loss is native MSE +
  0.1 × native MAE + 0.05 × patch-boundary penalty.
- **Validation** (every 500 steps and final step): `val/{dataset}/{method}/{metric}`
  compares `model` with `trilinear` using `mae`, `psnr` and `ssim` after
  synthetic degradation. `val/{dataset}/native_input/mae` separately measures
  consistency with the original observations without degrading the input.
- **Images** (each epoch end, normally every 500 steps and at the final step):
  `train/{dataset}/input_above_prediction` and `val/{dataset}/input_above_prediction`.
  Each panel labels its central **XY, XZ, YZ** slices from left to right.
  The matching `{stage}/{dataset}/legend` text card gives the sample step,
  epoch-end step, row meanings and ZYX spacing in nanometres.

Training rows, top to bottom: noisy observation `x1`, actual model input
`x(t)` at the sampled diffusion time, single-pass denoised estimate, and
measured EM. Axes follow the training augmentation. Rank zero keeps only
the first crop's 2D slices for each dataset it sees that epoch. The estimate
comes from the original training pass before its update, with no extra inference.

Validation rows: degraded input `x1`, final denoised output after the configured
Euler steps (35 by default), and measured EM. Metrics average eight fixed
crops per dataset by default; images show the first one. In both panels the
measured EM is displayed on the 4 nm grid by nearest cell, not as 4 nm ground
truth. Both validation paths use the same diffusion step count. Sanity checks
write no images. Step timing goes to the status log, not TensorBoard.

## What is supervised

All arrays and pitch tuples are **ZYX**. The loader samples raw uint8 `main`
HDF5 crops, balanced across SNEMI3D/Kasthuri, CREMI3D and MICrONS. It holds out
AC3/AC4 (including their section range in the large training volume), CREMI C
and the MICrONS x70000/y90000 crop. Input files are read-only. Intensities
outside `.h5.norm.json` bounds are clipped; without a sidecar the range is
0–255. `--check` reports clipping on a center sample, not the whole volume.

At 4 nm spacing, 480³ covers 1,920 nm per axis: 64×320×320, 48×480×480 or
48×240×240 native cells respectively. The 240³ grid covers 960 nm per axis:
32×160×160, 24×240×240 or 24×120×120. Upsampling uses cell centres and physical pitches,
not ratios of rounded array sizes. Reduction averages whole blocks on aligned
integer grids and weights cells by physical overlap for fractional or shifted grids.

Training shuffles Z, Y and X together with their voxel spacings once per
batch. Within that grid, each group of 16 independent crops gets all **16
orientations** in random order: eight combinations of axis flips, each with
or without a 90° turn in an equal-spacing plane. The plane can be XY, XZ
or YZ after the shuffle. Smaller batches sample without replacement. If all
three pitches differ, only the eight flips preserve the shared grid.

The loader reorients the native crop before generating both the target and
the noisy observation. It never duplicates the batch or interpolates a
rotation. Validation, sanity checks and inference keep the original orientation.
On anisotropic data we degrade a measured in-plane axis and add noise.
Some batches keep the native pitch.
The flow starts at the interpolated observation (`t=1`). Its clean endpoint
(`t=0`) averages back to the original measurements. Whole-cell ratios use
repetition; fractional ratios use a correction computed from cell overlaps.
Shared cells can require values outside `[0,1]` in this internal coordinate.
It is not a fine-resolution label.

Training and every reverse step bound predicted intensities to `[0,1]` before
averaging or integration. The loss scores only fully covered measured cells.
A separate penalty discourages discontinuities in the correction across token boundaries.
True 4 nm isotropic inputs can instead be degraded to any of the seven coarser
acquisitions and supervised directly.

Native-grid MAE, PSNR and SSIM measure recovery after synthetic degradation.
They cannot establish 4 nm axial resolving power from 30–40 nm sections.

## Tiled reconstruction

```bash
conda activate voxel

CUDA_VISIBLE_DEVICES="0" \
PYTHONPATH="$(pwd)" \
python -m voxeldit2.inference data/SNEMI3D/AC3_cc_inputs.h5 outputs/AC3_4nm.h5 \
  --checkpoint outputs/cpt/last.pt --steps 1
```

For files without pitch metadata, supply `--spacing Z Y X` in nm. Standalone
inference defaults to one step; use `--steps 35` to match the default validation
sampler. The checkpoint selects the tile size. With H/16 and AR, 480³ tiles
advance 384 voxels with a 48-voxel margin per side; 240³ tiles advance 192
with a 24-voxel margin. The full output shape follows the source extent.
The new uint8 `main` dataset records output and input spacing, normalization
bounds, [source registration](docs/DATASETS.md#reconstruction-coordinates) and
completion. The final name appears only after the file closes;
existing destinations are never replaced. Use a filesystem supporting hard
links and enough space for uncompressed chunks and a safety margin (over
500 GiB for a full MICrONS stack).

The architecture builds on *PixelDiT2: Representation-Grounded Pixel Diffusion
Transformers* (arXiv:2609.24919). The [source license](LICENSE) does not grant
rights to separately supplied datasets or weights. Preserve their terms and notices.