# VoxelDiT2 installation

Run these commands from the directory containing `configs/`, `voxeldit2/`
and [requirements.txt](requirements.txt). No editable install is needed.
The tested platform is Linux x86-64, Python 3.15.3 and PyTorch 2.15.0+cu134.
For training, use a CUDA 13.4 compatible driver and GPUs with BF16 support.
The full 480³, batch-2 configuration was tested on GPUs with 248 GiB each.
Distributed training splits batches, not the memory needed for each crop.
For smaller GPUs, try `--model.checkpointing=true`, `--data.batch_size=1` or `--model.crop=240`.
The output filesystem must support file locking and hard links.

## 1. Install the runtime

Skip `conda create` if `voxel` already exists. Install the CUDA build separately
so the CUDA wheel index does not select versions of unrelated packages.
For an existing environment, rerun the requirements install. Joint SFT uses
SciPy for label targets in the CPU workers, or cuCIM on the GPUs (see below).
Building `h5py` from source needs HDF5, a C compiler and `pkg-config`.

```bash
conda create -y -n voxel python=3.15 pip hdf5 pkgconfig
conda activate voxel
python -m pip install uv==0.14.0

python -m uv pip install --python "$CONDA_PREFIX/bin/python" \
  --index https://download.pytorch.org/whl/cu134 torch==2.15.0+cu134
HDF5_DIR="$CONDA_PREFIX" python -m uv pip install --python "$CONDA_PREFIX/bin/python" \
  -r requirements.txt
python -m uv pip check --python "$CONDA_PREFIX/bin/python"
```

Optional: compute the SFT label targets on the GPUs (`data.gpu_targets: true`,
set in [iso4nm_sft.yaml](configs/iso4nm_sft.yaml)). cuCIM declares scikit-image and
image codec dependencies without a Python 3.15 build. Its distance transform needs
only CuPy, so install cuCIM without them. `pip check` then reports those two as missing.

```bash
python -m pip install cupy-cuda13x==14.3.0 lazy-loader==0.6
python -m pip install --no-deps --extra-index-url https://pypi.nvidia.com cucim-cu13==26.12.0
```

Optional: run the CPU tests. They generate small temporary volumes and do
not require any real data, model weights or network access. Omit
`CUDA_VISIBLE_DEVICES=""` to also test the CUDA loader on a visible GPU.

```bash
python -m uv pip install --python "$CONDA_PREFIX/bin/python" pytest==9.2.0
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q
```

## 2. Supply local data and weights

`data/`, `weights/` and `outputs/` are local, ignored paths. `data/` can
be a directory or a symlink. The default [configuration](configs/iso4nm_cpt.yaml)
lists the required images under `SNEMI3D/`, `CREMI3D/`, `MICRONS/` and `FIB-SEM/`.
For the mouse cortex and fly fan-shaped body, [create the train and validation
views](docs/DATASETS.md#fib-sem-splits) before checking the inputs.
For another collection, make a local YAML with the appropriate spacing and
disjoint training and validation files. See [data conventions](docs/DATASETS.md).

For continued pretraining, supply a licensed PixelDiT2-H/16 EMA checkpoint at
`weights/pixeldit2_h16_in256_ep600.ckpt` or pass `--model.init=/path/to/model.ckpt`.
The loader expects a PyTorch `state_dict` with `ema_denoiser.*` tensors.
It adapts the RGB input and output weights to grayscale voxel patches and
checks the transformer weights strictly. It never downloads a model.

For [joint SFT](README.md#joint-fine-tuning-sft), supply the
[paired labels](docs/DATASETS.md#sft-label-pairs) and a native reconstruction
checkpoint at `outputs/cpt_lightning/best.ckpt`. No PixelDiT2 file is needed.
The SFT config uses a separate `outputs/sft_lightning` directory.

`--model.init=null` explicitly requests random weights for a new fit.
New fits require a missing or empty `--trainer.default_root_dir` (default
`outputs/cpt_lightning`). Resume with `fit --ckpt_path outputs/cpt_lightning/last.ckpt`
and the original configuration. `best.ckpt` holds weights selected by validation,
not optimizer state. Existing `.pt` files are only for explicit inference.
See [checkpoint recovery](README.md#checkpoints-and-resume) for interrupted saves.

## 3. Verify before launching

Run one of these checks. Use the same overrides when launching training.

```bash
python -m voxeldit2.train fit -c configs/iso4nm_cpt.yaml --check
python -m voxeldit2.train fit -c configs/iso4nm_cpt.yaml --check \
  --data.data_root=/path/to/data --model.init=/path/to/model.ckpt
python -m voxeldit2.train fit -c configs/iso4nm_sft.yaml --check
```

The default check should report 18 training and 7 validation volumes. It
checks weight shapes, volume headers, file identity across splits and
normalization. SFT additionally checks 13 training and 4 validation pairs.
It uses the training crop filter on each source and reads
the same 32 validation crops as the default run. It reports visible CUDA
devices without starting a GPU step or writing a checkpoint.
Training also runs a [Lightning sanity check](README.md#automatic-sanity-check)
before the first optimizer update, including on resume.

Use the [two-step smoke test](README.md#smoke-test) to exercise training,
validation, logging and checkpointing together in a fresh directory.
