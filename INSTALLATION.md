# VoxelDiT2 installation

Run these commands from the project root in Bash or Fish 4. No editable install is needed.
The tested platform is Linux x86-64, Python 3.15.3 and PyTorch 2.15.0+cu134.
For GPU training, use a CUDA 13.4 compatible driver and GPUs with BF16 support.
The full 480³, batch-2 configuration was tested on GPUs with 248 GiB each.
Gradient checkpointing is enabled by default. Each DDP rank still needs the full model
and optimizer state. For smaller GPUs, try `--data.batch_size=1` or `--model.crop=240`
for activations, or reduce `--model.width` for a smaller model on a fresh run.
The output filesystem must support file locking and hard links.

## Install the runtime

Skip `conda create` if `voxel` already exists. Install the CUDA build separately
so the CUDA wheel index does not select versions of unrelated packages.
For an existing environment, rerun the [requirements](requirements.txt) install.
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

### GPU targets

The [joint profile](configs/iso4nm_joint_scratch.yaml) computes uncached label
targets on CUDA when available. Install the packages below, or use
`--data.gpu_targets=false` to compute them with SciPy on the CPU while
training on a GPU. CPU runs and `--check` do not need CuPy or cuCIM.

```bash
python -m pip install cupy-cuda13x==14.3.0 lazy-loader==0.6
python -m pip install --no-deps --extra-index-url https://pypi.nvidia.com cucim-cu13==26.12.0
python -c "from cucim.core.operations.morphology import distance_transform_edt"
```

Only the distance transform is used. The `--no-deps` install skips cuCIM's
image-processing dependencies that lack Python 3.15 builds. After this step
`pip check` can report missing `scikit-image` and `nvidia-nvimgcodec-cu13`.

## Run the tests

The [test suite](tests/iso4nm) uses temporary synthetic volumes. It needs
no training data, checkpoints or network access.

```bash
python -m uv pip install --python "$CONDA_PREFIX/bin/python" pytest==9.2.0
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 python -m pytest -q tests/iso4nm
```

Omit `CUDA_VISIBLE_DEVICES=""` to include GPU checks on a visible device.
The cuCIM comparison also requires the [GPU target packages](#gpu-targets).
The optional boundary comparison skips when scikit-image is unavailable.

## Supply local images and labels

`data/` and `outputs/` are local, ignored paths. `data/` can
be a directory or a symlink. The [configuration](configs/iso4nm_joint_scratch.yaml)
lists the required images under `SNEMI3D/`, `CREMI3D/`, `MICRONS/` and `FIB-SEM/`.
Supply the [paired labels](docs/DATASETS.md#label-pairs) listed in `data.label_pairs`.
For the mouse cortex and fly fan-shaped body, [create the train and validation
views](docs/DATASETS.md#fib-sem-splits) before checking the inputs.
For a different collection, set the spacing, disjoint splits and registered
label pairs in a local copy of the profile. See [data conventions](docs/DATASETS.md).

Next, [check the inputs](README.md#check-inputs). The optional
[two-step smoke test](README.md#smoke-test) also exercises training,
validation, logging and checkpointing in a fresh directory.
