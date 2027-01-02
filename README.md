# VoxelDiT2

VoxelDiT2 reconstructs electron microscopy (EM) on a **4 nm isotropic output
grid**. One transformer learns intensity, instance foreground and soft
distance to the boundary directly in voxel space. Training and
[tiled inference](#tiled-reconstruction) use local files only.

See [installation and tests](INSTALLATION.md), [datasets](docs/DATASETS.md)
and [terminology](docs/TERMINOLOGY.md). Run `conda activate voxel`, then
run the commands below from the project root.

## Joint training from scratch

The [joint profile](configs/iso4nm_joint_scratch.yaml) trains all three heads
from scratch for **100,000 updates on one GPU** by default, falling back to
CPU without CUDA. Supply raw images and [paired labels](docs/DATASETS.md#label-pairs)
under `data/`. On CUDA, install the [GPU target packages](INSTALLATION.md#gpu-targets)
or add `--data.gpu_targets=false` to compute uncached targets on the CPU.

Optional: [run `scripts/precompute_targets.py`](docs/DATASETS.md#optional-target-cache)
before a new fit. Keep the same target cache coverage in `outputs/joint_targets`
throughout the run.

### Check inputs

```bash
python scripts/train.py fit -c configs/iso4nm_joint_scratch.yaml --check
```

This CPU check verifies headers, normalization, split membership and available
registration metadata. It probes each training volume, retrying up to three
times for sparse labels, and replays all 32 fixed validation crops.
Expect **18 training volumes (13 paired)** and **7 validation
volumes (4 paired)**, with support counts for each head. The visible CUDA
device count is informational. The check runs no model and writes no checkpoint.

Use the same overrides for the check and fit, e.g. `--data.data_root=/path/to/data`
or `--model.crop=240`. The [Lightning CLI](voxeldit2/train.py) links
`seed_everything` and `model.crop` to both model and data settings.
Run `python scripts/train.py fit --help` for options.

### Smoke test

This optional run exercises rotation, eligible section dropout, validation,
logging and checkpointing. Use a separate empty directory: the two-step
learning-rate schedule is only for this test.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 \
python scripts/train.py fit -c configs/iso4nm_joint_scratch.yaml \
  --trainer.max_steps=2 --trainer.default_root_dir=outputs/check \
  --model.rotation_every=1 --model.section_dropout=1
```

### Start training

For a new fit, `--trainer.default_root_dir` (default `outputs/joint_scratch`)
must be absent or empty. To continue a run, [resume explicitly](#checkpoints-and-resume).
For one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train.py fit -c configs/iso4nm_joint_scratch.yaml
```

For **eight GPUs**, launch one rank per GPU with `torchrun`:

```bash
CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7" \
PYTORCH_ALLOC_CONF=expandable_segments:True \
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
torchrun --standalone --nproc-per-node=8 scripts/train.py fit \
  -c configs/iso4nm_joint_scratch.yaml --trainer.devices=8 --trainer.strategy=ddp >> joint_scratch.log
```

Rank zero displays the step, learning rate and **all-rank means** for loss
and native MAE. `foreground_loss` and `medial_loss` show the last supported
mean for each head. The validation bar counts dataset groups.
Redirecting stdout as above keeps the live bar and errors on stderr.
Redirecting both streams disables live updates.

For a persistent terminal, start `tmux new -s voxel-joint` before launching.
Detach with `Ctrl-b d` and reattach with `tmux attach -t voxel-joint`.

### Automatic sanity check

Before the first update of a fresh fit or resume, Lightning runs the model on
the first two validation groups (`trainer.num_sanity_val_steps=2`): SNEMI3D
and CREMI3D. Each rank gets up to one fixed crop per group for synthetic,
native-input and rotated native-input passes. This does not advance the step,
save checkpoints or log TensorBoard events.

Full validation runs at each epoch boundary (`data.steps_per_epoch`, default
500 updates) and at the end. `model.val_diffusion_steps` sets the reverse steps per
trajectory, independently of the training schedule. Validation and export
default to one reverse step followed by one measurement correction.

### Run settings

The peak learning rate is `1e-5` after 500 warmup steps. The supported
precisions are `bf16-mixed` (CUDA default) and `32-true` (CPU default).
Resampling and scoring stay in FP32.

`model.width=2560` is the transformer channel count, independent of the
8,000 voxels in each 20³ window. The 32-block model has 3.88B parameters.
DDP replicates weights, gradients and AdamW state on every GPU (about 58 GiB
per rank before activations and communication buffers).

With `model.checkpointing=true` (default), Lightning's `configure_model()`
wraps each transformer block for native PyTorch non-reentrant activation
checkpointing. Backward recomputes block activations to save memory. The
blocks run without `torch.compile` so replay uses the same operations across
grid sizes. The fine readout still compiles on CUDA. Validation and no-gradient
probes do not replay. `trainer.enable_checkpointing` controls **disk saves**
independently.

`data.batch_size=2` and `data.workers=24` are **per rank**. Eight GPUs at
these defaults give 16 crops per update and 192 persistent loader processes.
`OPENBLAS_NUM_THREADS=1` limits CPU thread pools in workers. Set
`--data.workers=0` for synchronous loading without prefetch.

Workers read uint8 HDF5 crops on the CPU. Paired crops are screened on
the CPU before reading labels. On CUDA, unpaired crops are screened on
the GPU and a separate stream prepares up to two batches ahead. Retries
follow the same seeded draw order. Lightning normalizes in FP32. During a fit,
each GPU caches up to 256 MiB of fixed validation crops, masks and targets.
Training crops are not cached across epochs.

Supported crop sizes are **480³** (default) and **240³**. Use a separate
run directory for each. With stride 16, the transformer refines
120³ → 240³ → 480³ (27,000 fine tokens) or 60³ → 120³ → 240³ (3,375 fine
tokens). It pads 60³ and 120³ to 64³ and 128³, then trims before upsampling.
Use `--model.ar=false --trainer.default_root_dir=outputs/single` for the
single-scale baseline. Custom attention heads need at least 8 channels per
head, divisible by 4, to encode all three axes.

### Checkpoints and resume

Only native joint `.ckpt` files are supported. The run directory contains:

- `config.yaml`: the resolved settings of the initial fit.
- `last.ckpt`: full state for resume, including the model, Lightning loop,
  AdamW, scheduler, callbacks, world size and input manifest. Saved at step 1,
  every `save_every` steps (default 1,000) and the final step.
- `best.ckpt`: weights for validation or inference, updated after a complete
  validation when `val/mean_segmentation_loss` decreases. This is the
  unweighted mean of the foreground and medial validation losses.
  `val/mean_corrected_mae` is a reconstruction diagnostic, not a ranking metric.

Resume with the run's **saved config and its own `last.ckpt`**:

```bash
python scripts/train.py fit -c outputs/joint_scratch/config.yaml \
  --ckpt_path outputs/joint_scratch/last.ckpt
```

For an eight-GPU run, replace `python` with `torchrun --standalone --nproc-per-node=8`
and use the original device environment. Keep the run directory, world size,
data, sampling, model, precision and clipping settings unchanged. Changing
`data.workers` preserves crop order by step and rank. Resume checks AdamW
state and the saved learning-rate schedule, and preserves a `best.ckpt`
newer than `last.ckpt`.

To extend a run, add `--trainer.max_steps=200000` and raise `--trainer.max_epochs`
if you set an epoch limit. The learning rate holds at its final value beyond
the original schedule. If interrupted before the first save, start in a fresh
directory.

At width 2,560, allow about 120 GB for checkpoints and temporary files, plus TensorBoard logs.
Only one job can write a run directory. Keep the built-in atomic checkpoint
writer and reserve `best.ckpt` and `last.ckpt` for it. Nonfinite loss, validation
metrics, weights or optimizer state stop training before replacing good checkpoints.

### Standalone validation

Pass an explicit checkpoint with the fitted model and data settings.
Validation does not write training logs or replace checkpoints.

```bash
python scripts/train.py validate -c outputs/joint_scratch/config.yaml \
  --trainer.devices=1 --trainer.strategy=auto --ckpt_path outputs/joint_scratch/best.ckpt
```

For [artifact evaluation](#artifact-evaluation-and-export), append
`--origins 4 --smooth-correction --artifact-metrics` or any subset.

## Tiled reconstruction

Inference needs only a source HDF5 volume and a joint checkpoint. With or
without `--segmentation`, it looks for `outputs/joint_scratch/best.ckpt`
first, then `outputs/joint_scratch/last.ckpt`. Use `--checkpoint` to select
a specific file. By default it computes and writes only `main`:

```bash
python -m voxeldit2.inference data/SNEMI3D/AC3_cc_inputs.h5 outputs/AC3_4nm.h5 \
  --spacing 30 6 6
```

Supply `--spacing Z Y X` in nm if pitch metadata is missing. `--steps`
defaults to 1; set it to match a nondefault validation sampler. To export
all three aligned fields with an explicit checkpoint:

```bash
python -m voxeldit2.inference data/SNEMI3D/AC3_cc_inputs.h5 outputs/AC3_joint.h5 \
  --spacing 30 6 6 --checkpoint outputs/joint_scratch/best.ckpt --segmentation
```

`--segmentation` adds `foreground` and `medial` to the same file. Divide
these uint8 maps by 255 to recover scores in `[0,1]`. They come from `t=1`
even in multistep inference. They are not instance IDs or binary skeletons.
Only the intensity field `main` receives measurement correction.

The checkpoint sets the tile size. With stride 16 and AR, 480³ tiles advance
384 voxels; 240³ tiles advance 192. Where possible, write boundaries move
within the overlap to avoid splitting native cells. Output covers the full
source extent. The uint8 `main` dataset records spacing, normalization
bounds, `diffusion_steps`, `measurement_consistency`, `section_masking`,
[source registration](docs/DATASETS.md#reconstruction-coordinates) and completion.

The final name appears only after the file closes. Existing destinations
are never replaced. Use a filesystem supporting hard links and allow space
for uncompressed chunks and a safety margin: over 500 GiB for one full
MICrONS intensity volume, roughly three times that for all fields.

### Artifact evaluation and export

`--origins 4` and `--smooth-correction` are independent options for standalone
validation and export. Neither affects validation during `fit` or checkpoint
selection.

At stride 16 the four ZYX offsets are `(0,0,0)`, `(8,8,8)`, `(3,5,11)` and
`(11,13,3)`. Each runs a complete Euler trajectory sequentially. Registered
intensities and first-pass sigmoid scores are averaged over actual coverage
before correction or quantization. Export reads additional context without
moving the output cuts. Smooth correction interpolates three masked residual
updates before the final cell-average correction on `main` only. HDF5 records
`origins` and `origin_offsets_zyx` on every field and `smooth_correction` on `main`.

`--artifact-metrics` is for **standalone validation only**. It adds one
shifted native-input evaluation per view. Under `val/{dataset}/`:

- `phase_cv_{z,y,x}` measures variation of mean absolute gradients over
  patch positions for `model`, `corrected`, `foreground` and `medial`.
  Compare `mean_gradient_{z,y,x}` too: less variation can mean lost detail.
- `cell_jump_{z,y,x}` compares gradients across acquisition bins with those
  inside them, before and after correction. Ratios near one suggest less grid bias.
- `shift_mae` compares aligned `native_input`, `foreground` and `medial`
  predictions. `foreground/boundary_f1` scores exact foreground transitions
  across valid native voxel faces.

Unsupported scores are omitted. Check MAE, SSIM, foreground Dice, boundary
F1 and medial MAE alongside these diagnostics. Use synthetically degraded
4 nm FIB-SEM for a reconstruction check against fine measurements.

## Joint supervision

Every crop trains reconstruction. All three heads are present, but unpaired
crops skip the foreground and medial readouts. Paired crops use the degraded
observation at `t=1` without blending in clean EM. Both segmentation heads
use the finest token features. Their sigmoid scores are averaged in FP32 over
fully covered **native label cells**, including fractional pitches. Labels
are never upsampled for supervision. Validation scores the first native-input
pass, not the synthetic reconstruction test.

`train/loss` combines reconstruction, weighted foreground and medial losses,
their seam penalties and the scheduled translation consistency terms.
Each segmentation seam term measures the squared step in a 4 nm score across
the stride-16 grid, beyond the slope on either side. All four voxels in
the difference must have valid support for that head.
The foreground loss averages masked binary cross-entropy and soft Dice loss.
The medial loss uses Smooth L1 (`beta=0.1`). Each head uses its own
[support mask](docs/DATASETS.md#native-targets-and-support) and averages
over supported crops across ranks. Validation requires support for both heads.

### Overlap and translation consistency

`model.patch` is the **stride**. With `patch: 16` and `patch_halo: 2`, token `i`
reads and writes `[16i−2, 16i+18)` on each axis. Adjacent 20³ windows share
four voxels. The overlap is blended in FP32 with normalized raised-cosine
weights, including at edges and corners. The token count and coarse-to-fine
scales are unchanged. `spatial_refinement` adds a zero-initialized 3³ residual
filter after fine-grid assembly. It uses one kernel independently on the
intensity residual and the two logits, without mixing channels.

On steps 2, 6, 10, … (`shift_every: 4`), one extra no-gradient pass per rank
sees a signed sub-patch translation of the first crop's exact noisy state.
The loss compares aligned, valid overlap without wraparound. It adds masked
MAEs for reconstruction and, on paired crops at `t=1`, foreground and medial
probabilities. A fine voxel is supported only if all native cells it overlaps
are complete and valid. Each term uses its own global count of supported probes. The default
weights `reconstruction_shift_weight`, `foreground_shift_weight` and
`medial_shift_weight` are 0.1, 0.05 and 0.05. TensorBoard reports
`train/{reconstruction,foreground,medial}_shift_mae` only in supported windows.
Setting all three to zero skips the extra pass.

For an ablation without overlap, refinement or shift loss, start a new fit:

```bash
python scripts/train.py fit -c configs/iso4nm_joint_scratch.yaml \
  --trainer.default_root_dir=outputs/no_overlap \
  --model.patch_halo=0 --model.spatial_refinement=false \
  --model.reconstruction_shift_weight=0 --model.foreground_shift_weight=0 --model.medial_shift_weight=0
```

Keep the seed, splits, world size and training budget fixed. In separate
run directories, enable the two-voxel halo, then refinement, then shift loss.
Compare all four combinations of origins and correction on each checkpoint.

## TensorBoard

Run `tensorboard --logdir outputs/joint_scratch` or substitute your run
directory. Other Lightning loggers receive scalars only. Use
`--trainer.logger=false` to disable event logging. Step timing goes to stdout.

- **Training:** `train/loss`, `train/native_mae`, `train/seam` and `train/lr`
  are logged on the first step, every 10 steps, at epoch and checkpoint
  boundaries and on the final step. `train/reconstruction_loss` combines
  native MSE, MAE and the seam penalty (weights 1, 1 and 0.2), plus weighted
  rotation error on probe steps. `train/rotation_mae` averages only probes.
- **Masking:** `train/invalid_fraction` and `val/{dataset}/invalid_fraction`
  count defects and black native targets. `train/section_dropout_fraction`
  counts crops with a synthetic gap separately.
- **Validation:** `val/{dataset}/{method}/{metric}` reports `mae`, `psnr`
  and `ssim` after synthetic degradation. Compare `model` and `corrected`
  against `trilinear` and `backprojection` (three interpolated residual
  updates and the final correction, without a model). `val/mean_corrected_mae`
  weights dataset groups equally.
- **Input consistency:** `val/{dataset}/native_input/` reports `mae` and
  `corrected_mae` on undegraded inputs. `rotation_mae` compares the prediction
  with its inverse-rotated counterpart before correction, cycling planes by
  view. Neither agreement nor equivariance proves missing detail was recovered.

### Reconstruction images

At epoch end, `{stage}/{dataset}/input_above_prediction` shows central
**XY, XZ, YZ** slices from left to right. The matching `legend` gives the
sample step, epoch-end step, row meanings and ZYX spacing. Coarser cells
repeat for display. The optional **Valid targets** row marks exclusions in black.

- **Train:** noisy observation `x1`, actual model input `x(t)`, denoised
  estimate before the update and measured EM. Rank zero keeps the first
  crop it sees per dataset. `Synthetic gap` gives the augmented axis and
  zero-based section index.
- **Validation:** degraded input `x1`, corrected estimate and measured EM.
  Images show the first view; reconstruction metrics average all eight
  fixed views per dataset by default.

### Segmentation images and scalars

After each epoch, open **Images** for these paired train and validation tags:

- `{stage}/{dataset}/instance_foreground`: white is one (instance interior);
  black is zero (background or inner boundary).
- `{stage}/{dataset}/soft_distance_to_boundary`: zero wherever the foreground is zero,
  one along the center line of each instance.

Rows are central **XY, XZ, YZ** planes. Columns compare measured EM, 4 nm prediction,
the native-grid mean used for loss and the native target. Pink marks excluded
targets, distinct from a valid zero. Native cells are repeated only for display.
The `segmentation_legend` text card explains the score scales and sample step.
Panels use a supported pair even when the first view is unlabeled or belongs
to another rank. Unpaired groups such as FIB-SEM get reconstruction panels only.

`foreground_loss`, `foreground_dice` (threshold 0.5), `medial_loss`, `medial_mae`,
`foreground_seam` and `medial_seam` appear under `train/`, `val/` and
`val/{dataset}/` only where supported.

## Reconstruction targets and augmentation

Arrays and pitch tuples use **ZYX** order. Training samples a group uniformly
from SNEMI3D/Kasthuri, CREMI3D, MICrONS and FIB-SEM, then a volume uniformly
within the group. FIB-SEM validation uses four fixed crops from each
[held-out region](docs/DATASETS.md#fib-sem-splits). The loader reads HDF5
`main` and [normalization sidecars](docs/DATASETS.md#joint-training-inputs)
without modifying them.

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

The loader [screens for section defects](docs/DATASETS.md#section-defects)
before normalization. Neighbouring sections fill real gaps for input only.
Degraded cells touching a defect are excluded from correction. MAE and MSE
also exclude individual target voxels at or below the normalization floor,
without discarding healthy tissue in the same section. Neither black predictions
nor synthetic gaps hide errors against valid targets.

On anisotropic data we add noise and degrade one in-plane axis; 25% of training
batches keep the native pitch. With `model.section_dropout=0.1`, each eligible training
crop has a 10% chance of replacing one intact interior observation with the
average of its two neighbours. Its target remains intact. The model sees `t=1`
on that crop so the clean section cannot leak through the flow state. This
augmentation is never applied to validation or export.

Every `model.rotation_every=4` optimizer steps, each rank also rotates the first
crop's exact state 90° in XZ, YZ or XY, permuting the observed pitches but
keeping time, noise and gaps paired. The inverse-rotated prediction is a
no-gradient reference for the normal prediction. `model.rotation_weight=0.1` scales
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

## Python API and code map

Import `VoxelDiT2` with `from voxeldit2 import VoxelDiT2`.
`model(x, t, spacing)` returns the intensity estimate with the input cube's
`[B, 1, Z, Y, X]` shape. Use scalar time or one value per sample (`[B]` or
`[B, 1]`) and a shared ZYX spacing triple or `[B, 3]` spacings in nanometres.
`image, logits = model(x, t, spacing, return_segmentation=True)` also returns
`[B, 2, Z, Y, X]` logits in foreground, medial order.

In [voxeldit2/iso4nm](voxeldit2/iso4nm):

- `datasets/datamodule.py`: `JointDataModule` manages splits, manifests and distributed loaders.
- `datasets/lazy.py`, `datasets/targets.py` and `transforms/`: HDF5 crops, native targets, degradation and physical resampling.
- `models/`: the shared transformer and three voxel readouts.
- `modules/joint.py`: `VoxelDiT2Module` uses Lightning automatic optimization, `losses/` and `metrics/`.
- `callbacks/`: `JointLogging` reports metrics and TensorBoard panels; checkpoint callbacks protect run state.
- `inference/`: reverse flow and tiled prediction. Tests live in [tests/iso4nm](tests/iso4nm).

The architecture builds on *PixelDiT2: Representation-Grounded Pixel Diffusion
Transformers* (arXiv:2609.24919). The [source license](LICENSE) does not grant
rights to separately supplied datasets or weights. Preserve their terms and notices.