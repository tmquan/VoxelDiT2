import json
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import torch
import yaml

from scripts import precompute_targets
from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.datasets import intensity_range, normalize, section_validity
from voxeldit2.iso4nm.datasets.sections import scorable, screen_crop
from voxeldit2.iso4nm.inference import predict_volume


@pytest.mark.parametrize("origin", [None, (123, 45, 67)])
def test_signed_steps_register_export_without_orientation(tmp_path, tiny_grids, origin):
    src, dst = tmp_path / "raw.h5", tmp_path / "out.h5"
    with h5py.File(src, "w") as f:
        raw = f.create_dataset("main", data=np.full((4, 8, 8), 100, np.uint8))
        raw.attrs["voxel_step_zyx_nm"] = (-8, 4, -4)
        raw.attrs["offset_xyz"] = (1, 2, 3)
        if origin is not None:
            raw.attrs["origin_zyx_nm"] = origin
    model = VoxelDiT2(4, 16, 1, 2, patch_halo=1)
    predict_volume(model, src, dst, 16, (8, 4, 4))
    with h5py.File(dst) as f:
        assert set(f) == {"main"}
        assert tuple(f["main"].attrs["voxel_step_zyx_nm"]) == (-4, 4, -4)
        assert tuple(f["main"].attrs["origin_zyx_nm"]) == (origin or (56, 8, 36))


@pytest.mark.parametrize("step", [(-8, 4), (-8, np.nan, 4), (-4, 4, 4)])
def test_invalid_steps_never_publish_an_export(tmp_path, tiny_grids, step):
    src, dst = tmp_path / "raw.h5", tmp_path / "out.h5"
    with h5py.File(src, "w") as f:
        raw = f.create_dataset("main", shape=(4, 8, 8), dtype="u1")
        raw.attrs["voxel_step_zyx_nm"] = step
    with pytest.raises(ValueError, match="voxel_step_zyx_nm"):
        predict_volume(VoxelDiT2(4, 16, 1, 2, patch_halo=1), src, dst, 16, (8, 4, 4))
    assert list(tmp_path.iterdir()) == [src]


@pytest.mark.parametrize("low, supported", [(73.9999999, False), (73.99, True)])
def test_fractional_floor_matches_normalized_support(low, supported):
    raw = np.full((8, 8, 8), 74, np.uint8)
    raw[-1] = 40
    for device in ["cpu"] + ["cuda"] * torch.cuda.is_available():
        tensor = torch.as_tensor(raw, device=device)
        keep = normalize(tensor, (low, 174)) > 0
        assert bool(keep.any()) == supported
        for pixels in (raw, tensor):
            assert bool(screen_crop(pixels, low, raw.shape)[0]) == supported
            assert bool(scorable(pixels, low, None, raw.shape)) == supported
            mask = section_validity(pixels, low)
            assert torch.equal(torch.as_tensor(mask, device=device), keep)


@pytest.mark.parametrize("low, high", [(73.9999999, 74), (7e-46, 7.01e-46)])
def test_calibration_rejects_collapsed_float32_bounds_or_width(tmp_path, low, high):
    (tmp_path / "raw.h5.norm.json").write_text(json.dumps({"min": low, "max": high}))
    with pytest.raises(ValueError, match="raw.h5.norm.json"):
        intensity_range(tmp_path / "raw.h5")
    with pytest.raises(ValueError, match="intensity range"):
        normalize(torch.tensor([0, 74], dtype=torch.uint8), (low, high))


def test_precompute_requires_labels(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("model: {crop: 8}\ndata: {target_cache: targets}\n")
    with pytest.raises(SystemExit, match="label_pairs"):
        precompute_targets.main(["-c", str(config)])


@pytest.mark.parametrize(
    "gpu, args, device",
    [(False, [], "cpu"), (True, [], "cuda:0"), (True, ["--device", "cpu"], "cpu")],
)
def test_precompute_skips_only_training_holdout(
    tmp_path, tiny_grids, monkeypatch, gpu, args, device
):
    config = tmp_path / "config.yaml"
    pairs = []
    for split in ("train", "val"):
        pair = {"raw": f"{split}.h5", "label": f"{split}.labels.h5"}
        pairs.append(pair)
        for path in pair.values():
            with h5py.File(tmp_path / path, "w") as f:
                f.create_dataset("main", shape=(12, 8, 8), dtype="u1")
    spec = dict(train=["train.h5"], val=["val.h5"], spacing=[4, 4, 4], exclude_z=[8, 12])
    data = dict(
        data_root=str(tmp_path),
        target_cache=str(tmp_path / "targets"),
        batch_size=1,
        datasets={".": spec},
        label_pairs=pairs,
        gpu_targets=gpu,
    )
    config.write_text(yaml.safe_dump({"model": {"crop": 8}, "data": data}))
    write = Mock(return_value=config)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(precompute_targets, "write_target_file", write)
    precompute_targets.main(["-c", str(config), *args])
    assert write.call_count == 1 and write.call_args.args[0] == tmp_path / "val.labels.h5"
    assert write.call_args.kwargs["device"] == device
