# VoxelDiT2 installation

Run these commands from the directory containing `configs/`, `voxeldit2/`
and [requirements.txt](requirements.txt). No editable install is needed.
The tested platform is Linux x86-64, Python 3.15.3 and PyTorch 2.15.0+cu134.
For training, use a CUDA 13.4 compatible driver and GPUs with BF16 support.
The output filesystem must support file locking and hard links.

## 1. Install the runtime

Skip `conda create` if `voxel` already exists. Install the CUDA build separately
so the CUDA wheel index does not select versions of unrelated packages.
For an existing environment, rerun the requirements install to pick up
PyTorch Lightning and Rich for the terminal progress bars.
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

Optional: run the CPU tests. They generate small temporary volumes and do
not require any real data, model weights or network access.

```bash
python -m uv pip install --python "$CONDA_PREFIX/bin/python" pytest==9.2.0
OMP_NUM_THREADS=2 python -m pytest -q
```

## 2. Supply local data and weights

`data/`, `weights/` and `outputs/` are local, ignored paths. `data/` can
be a directory or a symlink. The default [configuration](configs/iso4nm_cpt.yaml)
lists the required raw files under `SNEMI3D/`, `CREMI3D/` and `MICRONS/`.
For another collection, make a local YAML with the appropriate spacing and
disjoint training and validation files. See [data conventions](docs/DATASETS.md).

For continued pretraining, supply a licensed PixelDiT2-H/16 EMA checkpoint at
`weights/pixeldit2_h16_in256_ep600.ckpt` or pass `init=/path/to/model.ckpt`.
The loader expects a PyTorch `state_dict` with `ema_denoiser.*` tensors.
It adapts the RGB input and output weights to grayscale voxel patches and
checks the transformer weights strictly. It never downloads a model.

`init=null` explicitly requests random weights for a new run. `--resume` loads
the full training state from `<output>/last.pt` (default: `outputs/cpt/last.pt`).
It starts a new run only when the output directory is missing or empty.
`<output>/best.pt` holds inference weights selected by validation, not optimizer state.
See [checkpoint recovery](README.md#checkpoints-and-resume) for interrupted saves.

## 3. Verify before launching

Run one of these checks. Use the same overrides when launching training.

```bash
python -m voxeldit2.train --check
python -m voxeldit2.train --check data_root=/path/to/data init=/path/to/model.ckpt
```

The default check should report 16 training and 5 validation volumes. It
checks weight shapes, volume headers, file identity across splits and
normalization. It uses the training crop filter on each source and reads
the same 24 validation crops as the default run. It reports visible CUDA
devices without starting a GPU step or writing a checkpoint.
Training also runs a [Lightning sanity check](README.md#automatic-sanity-check)
before the first optimizer update, including on resume.

For a short end-to-end check, use a fresh output directory. This uses the
[CPT default](README.md) of one reverse step and a final measurement correction:

```bash
PYTHONPATH="$(pwd)" python scripts/train.py steps=2 output=outputs/check
```
