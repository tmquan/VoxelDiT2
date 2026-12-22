# VoxelDiT2 installation

Set up Python 3.15, CUDA-enabled PyTorch and local EM data access from this
checkout. No other repository is required. The current checkout has no
installable Python package or training entry point.

Tested on Linux x86-64 with Python 3.15.3 and PyTorch 2.15.0+cu134. You need
Git, conda, an NVIDIA driver supporting CUDA 13.4, a C compiler and `pkg-config`.

## 1. Connect the EM data

Run once, skipping the clone if you already have the repository. The link
does not copy the datasets or replace an existing directory.

```bash
cd "$HOME"
git clone https://github.com/tmquan/VoxelDiT2.git
cd "$HOME/VoxelDiT2"
test -d "$HOME/data" && ln -sT "$HOME/data" data
test -L data && test data -ef "$HOME/data"
```

The local HDF5 images are under `data/SNEMI3D/`, `data/CREMI3D/` and
`data/MICRONS/`. The check below reads a single raw voxel, not a label.

## 2. Create the `voxel` environment

If `voxel` already exists, skip the creation command. HDF5 is needed to
build `h5py` from source on Python 3.15.

```bash
conda create -y -n voxel python=3.15 pip hdf5 pkgconfig
conda activate voxel
python -m pip install uv==0.14.0

HDF5_DIR="$CONDA_PREFIX" "$CONDA_PREFIX/bin/uv" pip install \
  --python "$CONDA_PREFIX/bin/python" \
  --index https://download.pytorch.org/whl/cu134 --index-strategy unsafe-best-match \
  torch==2.15.0+cu134 torchvision==0.29.2+cu134 \
  pytorch-lightning==2.6.6 torchmetrics==1.9.0 monai==1.6.2 einops==0.8.2 \
  hydra-core==1.3.8 omegaconf==2.3.1 numpy==2.5.5 scipy==1.18.1 \
  h5py==3.16.0 tifffile==2026.11.16 tensorboard==2.21.0 \
  timm==1.0.31 huggingface_hub==2.4.0 safetensors==0.8.0 \
  rich==15.0.0 tqdm==4.70.1 pytest==9.2.0 scikit-learn==1.9.1
"$CONDA_PREFIX/bin/uv" pip check --python "$CONDA_PREFIX/bin/python"
```

The explicit paths avoid picking up a user-wide `uv` or another interpreter.
The index strategy lets `uv` resolve the pinned builds across the official
PyTorch wheel index and PyPI. Use it only with trusted indexes.

## 3. Verify the environment and EM data

```bash
cd "$HOME/VoxelDiT2"
conda activate voxel
python - <<'PY'
import os, sys
from pathlib import Path
import einops, h5py, huggingface_hub, hydra, monai, numpy, pytorch_lightning
import safetensors, scipy, tensorboard, timm, torch, torchvision

assert sys.version_info[:2] == (3, 15) and sys.prefix == os.environ["CONDA_PREFIX"]
assert torch.cuda.is_available(), "Check the NVIDIA driver and CUDA wheel"
x = torch.randn(32, 32, device="cuda", requires_grad=True)
(x @ x.T).mean().backward()
assert torch.isfinite(x.grad).all()
root = Path("data")
assert root.is_symlink() and root.samefile(Path.home() / "data")
with h5py.File(root / "SNEMI3D/AC4_em_inputs.h5", "r") as f:
    print("EM (z,y,x):", f["main"].shape, "first voxel:", f["main"][0, 0, 0])
print(sys.executable, torch.__version__, "CUDA", torch.version.cuda)
PY
```

Expect `uv pip check` to report compatible packages and the Python check to
print the AC4 shape `(100, 1024, 1024)`, the interpreter under `envs/voxel`,
and CUDA `13.4`. In a new terminal, run `conda activate voxel` again.
