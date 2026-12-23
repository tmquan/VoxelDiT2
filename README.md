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
For the default run, confirm 16 training volumes, 5 validation volumes and
8 visible CUDA devices before continuing.

### Automatic sanity check

On fresh starts and resumes, Lightning shows **Sanity Checking** before the
first optimizer update. By default it checks the first two validation groups
(`num_sanity_val_steps=2`): SNEMI3D and CREMI3D. Each worker runs one fixed
crop per group through both reconstruction paths with `val_diffusion_steps`
(default 1), plus a rotated native-input pass. This runs the model, unlike `--check`.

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
  steps=2 rotation_every=1 section_dropout=1 output=outputs/check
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
is `batch_size` times the number of GPUs (16 for 2 crops on each of 8 GPUs).

Scheduled validation runs every 500 training steps and at the end. Both validation
and export default to **one reverse step and one measurement correction**.
`val_diffusion_steps` controls the number of model passes per validation volume.
The correction runs only after the last pass. Neither changes the training
length (`steps`), validation interval (`eval_every`) or training loss.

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

- `last.pt` is for **resume**. The first step, every 1,000 steps and the final
  step save model and optimizer state, step, original learning-rate schedule,
  config, GPU count and resolved input manifest.
- `best.pt` is for **inference**. After each complete validation, rank zero saves
  the model if `val/mean_corrected_mae` improves, including between `last.pt`
  saves. This is the equally weighted mean of the datasets' corrected MAEs on
  synthetic degradation. Resume keeps the previous best, even if it is newer
  than `last.pt`. Sanity checks and native-input consistency never select weights.

Both files live in `output` (default `outputs/cpt`). Allow about 35 GB for
checkpoints including temporary files, plus room for TensorBoard logs. Only one
job can write a run directory at a time. Nonfinite loss, validation metrics,
weights or optimizer state stop the workers before replacing good checkpoints.

**Upgrading a running CPT job:** wait for a completed `last.pt` save, stop the
old process, then rerun the full `--resume` command above. The model, AdamW and
step continue. The first successful masked validation preserves the old
`best.pt` as `best_unmasked.pt` before starting a new ranking. The two scores
are not directly comparable; look for `val/protocol` in TensorBoard. After the
upgrade, keep `section_dropout`, `rotation_weight` and `rotation_every` unchanged
when resuming.

The first loss is printed **before** the first save. Wait for
`Saved outputs/cpt/last.pt at step 1` in `cpt.log` before stopping. `last.pt.tmp` is
not a checkpoint. If the first save was interrupted and the directory still
contains the matching `config.yaml` but no `last.pt`, repeat the command
**without** `--resume` to restart at step 1. This cannot overwrite `last.pt`.

Resume with the original `output=...`, GPU count, data and training settings.
The trainer rejects a different `val_diffusion_steps` to keep TensorBoard
curves comparable. The original initializer is not needed to load a checkpoint.
Use a new `output=...` for different settings. To resume an older 35-step
run, pass `val_diffusion_steps=35`. Checkpoints from before configurable
validation use the one-step default.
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
  `train/native_mae`, `train/seam` and `train/lr`. The loss is valid native MSE +
  0.1 × valid native MAE + 0.05 × patch-boundary penalty, plus the weighted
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
one. In both panels the measured EM is displayed on the 4 nm grid by nearest
cell, not as 4 nm ground truth. If a crop has excluded targets, the extra **Valid
targets** row shows excluded regions in black. All validation passes use the
same diffusion step count. Sanity checks write no images. Step timing goes to
the status log, not TensorBoard.

## What is supervised

All arrays and pitch tuples are **ZYX**. The loader samples raw uint8 `main`
HDF5 crops, balanced across SNEMI3D/Kasthuri, CREMI3D and MICrONS. It holds out
AC3/AC4 (including their section range in the large training volume), CREMI C
and C+, and the MICrONS x70000/y90000 crop. Input files are read-only. Intensities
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
batches keep the native pitch. With `section_dropout=0.1`, each eligible training
crop has a 10% chance of replacing one intact interior observation with the
average of its two neighbours. Its target remains intact. The model sees `t=1`
on that crop so the clean section cannot leak through the flow state. This
augmentation is never applied to validation or export.

Every `rotation_every=4` optimizer steps, each rank also rotates the first
crop's exact state 90° in XZ, YZ or XY, permuting the observed pitches but
keeping time, noise and gaps paired. The inverse-rotated prediction is a
no-gradient reference for the normal prediction. `rotation_weight=0.01` scales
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
True 4 nm isotropic inputs can instead be degraded to any of the seven coarser
acquisitions and supervised directly.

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
  --checkpoint outputs/cpt/best.pt --steps 1
```

For files without pitch metadata, supply `--spacing Z Y X` in nm. Without
`--checkpoint`, inference prefers `outputs/cpt/best.pt` and falls back to
`outputs/cpt/last.pt`. For a nondefault validation sampler, pass the same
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

The architecture builds on *PixelDiT2: Representation-Grounded Pixel Diffusion
Transformers* (arXiv:2609.24919). The [source license](LICENSE) does not grant
rights to separately supplied datasets or weights. Preserve their terms and notices.