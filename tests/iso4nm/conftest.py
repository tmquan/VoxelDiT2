from pathlib import Path

import h5py
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from voxeldit2.iso4nm.datasets import Crops
from voxeldit2.iso4nm.transforms import FINE, fine_grid
from voxeldit2.train import main


@pytest.fixture
def tiny_grids(monkeypatch):
    """Run synthetic CPU cases at reduced scale without relaxing the production grid policy."""
    monkeypatch.setattr(fine_grid, "GRID_SIDES", (8, 16, 24, 32, 48, 64))


@pytest.fixture
def cfg(tmp_path, tiny_grids):
    """Tiny joint run with uint64 IDs that would collide in floating point."""
    folder = tmp_path / "EM"
    folder.mkdir()
    (tmp_path / "labels").mkdir()
    ids = np.full((24, 24, 24), 2**63 + 7, dtype=np.uint64)
    ids[:, :, 12:] += 1
    pairs = []
    rng = np.random.default_rng(42)
    for name in ("train", "val"):
        with h5py.File(folder / f"{name}.h5", "w") as f:
            f["main"] = rng.integers(0, 256, ids.shape, dtype=np.uint8)
        path = f"labels/{name}.h5"
        with h5py.File(tmp_path / path, "x") as f:
            f["main"] = ids
        pairs.append({"raw": f"EM/{name}.h5", "label": path})
    return {
        "seed_everything": 42,
        "trainer": {
            "accelerator": "cpu",
            "devices": 1,
            "max_steps": 1,
            "default_root_dir": str(tmp_path / "run"),
            "enable_model_summary": False,
        },
        "model": {
            "crop": 16,
            "patch": 4,
            "patch_halo": 1,
            "width": 32,
            "heads": 4,
            "depth": 1,
            "lr": 1e-5,
        },
        "data": {
            "data_root": str(tmp_path),
            "workers": 0,
            "batch_size": 1,
            "label_pairs": pairs,
            "gpu_targets": False,
            "target_cache": None,
            "datasets": {"EM": {"train": ["*.h5"], "val": ["val.h5"], "spacing": list(FINE)}},
        },
    }


@pytest.fixture
def fit(cfg):
    def run(*, steps=None, resume=False):
        options = {**cfg, "trainer": dict(cfg["trainer"])}
        if steps is not None:
            options["trainer"]["max_steps"] = steps
        if resume:
            options["ckpt_path"] = str(Path(options["trainer"]["default_root_dir"]) / "last.ckpt")
        return main({"fit": options})

    return run


@pytest.fixture
def events(cfg):
    def read():
        return EventAccumulator(cfg["trainer"]["default_root_dir"]).Reload()

    return read


@pytest.fixture
def visits(monkeypatch):
    seen = []
    get_item = Crops.__getitem__

    def record(self, index):
        seen.append(("train" if self.training else "val", index))
        return get_item(self, index)

    monkeypatch.setattr(Crops, "__getitem__", record)
    return seen
