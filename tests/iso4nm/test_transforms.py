import math

import h5py
import numpy as np
import pytest
import torch
from einops import reduce

from voxeldit2.iso4nm.datasets.lazy import Crops, _crop, _orient_crops
from voxeldit2.iso4nm.losses import seam_loss
from voxeldit2.iso4nm.transforms import (
    FINE,
    clean_lift,
    match_measurements,
    measured,
    native_shape,
    observation,
    resample,
)
from voxeldit2.iso4nm.transforms.degrade import DEGRADATIONS
from voxeldit2.train import main

CONFIG = "configs/iso4nm_joint_scratch.yaml"


@pytest.mark.parametrize("side", [16, 128, 256, 320, 479, 512])
def test_unsupported_isotropic_grids_are_rejected(side):
    with pytest.raises(ValueError, match="240 or 480"):
        main(["fit", "-c", CONFIG, "--check", f"--model.crop={side}"])
    with pytest.raises(ValueError, match="240 or 480"):
        Crops({"crop": side}, True)


def test_supported_grid_still_requires_whole_patches():
    with pytest.raises(ValueError, match="divisible"):
        main(
            [
                "fit",
                "-c",
                CONFIG,
                "--check",
                "--model.crop=240",
                "--model.patch=32",
            ]
        )


def test_fractional_pitch_is_not_rounded_or_stretched():
    planes = torch.arange(15.0).view(15, 1, 1)
    pooled = resample(planes, FINE, (30, 4, 4), (2, 1, 1))
    torch.testing.assert_close(pooled.flatten(), torch.tensor([24.5, 80.5]) / 7.5)
    ramp = torch.tensor([3.0, 9.0, 15.0]).view(1, 1, -1)
    fine = resample(ramp, (4, 4, 6), FINE, (1, 1, 4))
    torch.testing.assert_close(fine.flatten(), torch.tensor([3.0, 6.0, 10.0, 14.0]))


@pytest.mark.parametrize("pitch", [(40, 8, 8), (8, 40, 8), (8, 8, 40), (40, 4, 4)])
def test_integer_blocks_match_repetition_and_mean_gradients(pitch):
    side = 40
    dz, dy, dx = (s // 4 for s in pitch)
    shape = native_shape(side, pitch)
    raw = torch.rand(2, 1, *reversed(shape)).transpose(-3, -1)
    expected = raw.repeat_interleave(dz, -3).repeat_interleave(dy, -2).repeat_interleave(dx, -1)
    assert torch.equal(clean_lift(raw, pitch, side), expected)

    pred = torch.rand(2, 1, side, side, side, requires_grad=True)
    pooled, target = measured(pred, raw, pitch)
    mean = reduce(pred, "... (z dz) (y dy) (x dx) -> ... z y x", "mean", dz=dz, dy=dy, dx=dx)
    assert torch.equal(target, raw)
    torch.testing.assert_close(pooled, mean)
    torch.testing.assert_close(
        torch.autograd.grad(pooled, pred, raw)[0], torch.autograd.grad(mean, pred, raw)[0]
    )


def test_integer_ratios_still_honor_offsets_partial_cells_and_centres():
    coarse = (4, 4, 8)
    line = torch.arange(6.0).view(1, 1, 6)
    shifted = resample(line, FINE, coarse, (1, 1, 3), offset=(0, 0, 4))
    torch.testing.assert_close(shifted.flatten(), torch.tensor([1.5, 3.5, 5.0]))
    partial = resample(line[..., :5], FINE, coarse, (1, 1, 3))
    torch.testing.assert_close(partial.flatten(), torch.tensor([0.5, 2.5, 4.0]))
    enlarged = resample(line[..., :2], coarse, FINE, (1, 1, 4))
    torch.testing.assert_close(enlarged.flatten(), torch.tensor([0.0, 0.25, 0.75, 1.0]))


@pytest.mark.parametrize("pitch", DEGRADATIONS)
def test_all_acquisitions_preserve_constant_intensity(pitch):
    raw = torch.full((1, 1, 32, 32, 32), 0.25)
    torch.testing.assert_close(observation(raw, FINE, pitch, 32), raw)


@pytest.mark.parametrize(
    "pitch", [FINE, *DEGRADATIONS, (6, 30, 6), (8, 30, 8), (12, 6, 4), (4.5, 4.3, 7.5)]
)
def test_clean_lift_recovers_every_fully_observed_cell(pitch):
    side = 80
    raw = torch.rand(2, 1, *native_shape(side, pitch), generator=torch.Generator().manual_seed(4))
    endpoint = clean_lift(raw, pitch, side)
    assert endpoint.shape == (2, 1, side, side, side)
    measured_endpoint, target = measured(endpoint, raw, pitch)
    torch.testing.assert_close(measured_endpoint, target, atol=1e-6, rtol=1e-6)
    constant = clean_lift(torch.full_like(raw, 0.4), pitch, side)
    torch.testing.assert_close(constant, torch.full_like(endpoint, 0.4))


@pytest.mark.parametrize(
    "pitch,offset",
    [((40, 8, 8), (0, 0, 0)), ((30, 6, 6), (0, 0, 0)), ((30, 6, 6), (-6, -2, -4))],
)
def test_projection_recovers_cell_averages_in_rectangular_tile_cores(pitch, offset):
    shape = (31, 18, 21)
    axes = list(zip(shape, pitch, offset, strict=True))
    cells = [math.ceil((4 * n - start) / s) for n, s, start in axes]
    full = tuple(slice(int(start < 0), math.floor((4 * n - start) / s)) for n, s, start in axes)
    samples = 0.5 + 0.05 * torch.rand(*cells)
    pred = 0.4 + 0.05 * torch.rand(*shape)
    corrected = match_measurements(pred, samples, pitch, offset)
    projected = resample(corrected, FINE, pitch, cells, offset)
    torch.testing.assert_close(projected[full], samples[full], atol=1e-6, rtol=1e-6)


def test_projection_preserves_within_bin_detail_and_clips_saturated_voxels():
    pred = torch.tensor([[[0.2, 0.4, 0.9, 0.7, 0.0, 1.0]]])
    samples = torch.tensor([[[0.5, 0.6, 0.8]]])
    corrected = match_measurements(pred, samples, (4, 4, 8))
    torch.testing.assert_close(corrected, torch.tensor([[[0.4, 0.6, 0.7, 0.5, 0.3, 1.0]]]))
    with pytest.raises(ValueError, match="matching batch"):
        match_measurements(pred[None], samples, (4, 4, 8))
    with pytest.raises(ValueError, match="span"):
        match_measurements(pred, samples[..., :-1], (4, 4, 8))


def test_unmeasured_detail_is_not_used_as_a_label():
    x = torch.arange(20).remainder(2).float().view(1, 1, 20, 1, 1).expand(1, 1, 20, 20, 20)
    raw = torch.full((1, 1, 2, 20, 20), 0.5)
    got, target = measured(x, raw, (40, 4, 4))
    torch.testing.assert_close(got, target)
    assert seam_loss(x, 4) > 0
    assert seam_loss(torch.zeros_like(x), 4) == 0


def test_no_crop_intersects_held_out_sections():
    raw = np.broadcast_to(np.arange(40, 140)[:, None, None], (100, 4, 4))
    rng = np.random.default_rng(5)
    for _ in range(100):
        patch, _ = _crop(raw, (10, 4, 4), rng, (35, 67), low=0)
        assert patch.max() < 75 or patch.min() >= 107


@pytest.mark.parametrize("batch_size", [4, 16, 20])
def test_training_shuffles_16_orientations_without_changing_validation(
    tmp_path, tiny_grids, batch_size
):
    folder = tmp_path / "EM"
    folder.mkdir()
    # Exactly one possible crop, with a distinct value at each coordinate.
    raw = np.arange(101, 133, dtype=np.uint8).reshape(2, 4, 4)
    for role in ("train", "val"):
        with h5py.File(folder / f"{role}.h5", "w") as f:
            f["main"] = raw
    spec = {"spacing": [16, 8, 8], "train": ["train.h5"], "val": ["val.h5"]}
    cfg = dict(data_root=tmp_path, datasets={"EM": spec}, seed=42, batch_size=batch_size, crop=8)
    train = Crops(cfg, True)
    expected = {
        np.rot90(raw[::depth, :, ::mirror], k, axes=(1, 2)).tobytes()
        for depth in (1, -1)
        for mirror in (1, -1)
        for k in range(4)
    }
    section_axes = set()
    for index in range(12):
        batch = train[index]
        section_axis = batch.spacing.index(16)
        section_axes.add(section_axis)
        assert batch.section_axes == (section_axis,) * batch_size
        assert batch.observed[section_axis] == 16
        assert batch.raw.shape == (batch_size, 1, *native_shape(8, batch.spacing))
        views = batch.raw[:, 0].movedim(section_axis + 1, 1).mul(255).round().byte().numpy()
        for start in range(0, batch_size, 16):
            block = views[start : start + 16]
            orientations = {view.tobytes() for view in block}
            assert orientations <= expected and len(orientations) == len(block)
    assert section_axes == {0, 1, 2}
    torch.testing.assert_close(train[3].raw, Crops(cfg, True)[3].raw)
    validation = Crops(cfg, False)[0]
    assert validation.spacing == (16, 8, 8)
    assert validation.valid is None and validation.section_axes == (0,)
    torch.testing.assert_close(validation.raw, torch.from_numpy(raw)[None, None].float() / 255)


def test_unequal_pitches_only_allow_per_crop_flips():
    spacing, observed = (12, 8, 6), (12, 12, 6)
    crops = [np.arange(24).reshape(2, 3, 4) + 24 * i for i in range(8)]
    samples = [(crop, None) for crop in crops]
    views, pitch, coarse, axes = _orient_crops(samples, spacing, observed, np.random.default_rng(5))
    assert axes == (pitch.index(12),) * len(crops)
    undo = tuple(pitch.index(s) for s in spacing)
    assert tuple(coarse[i] for i in undo) == observed
    assert len({(view - 24 * i).tobytes() for i, (view, _) in enumerate(views)}) == 8
    for crop, (view, _) in zip(crops, views, strict=True):
        assert np.shares_memory(crop, view)
        assert view.transpose(undo).shape == crop.shape


def test_missing_input_and_single_plane_validation_fail_at_setup(tmp_path, tiny_grids):
    folder = tmp_path / "EM"
    folder.mkdir()
    for name in ("train", "val"):
        with h5py.File(folder / f"{name}.h5", "w") as f:
            f.create_dataset("main", shape=(5, 32, 32), dtype="u1")
    spec = {"spacing": [40, 4, 4], "train": ["train.h5", "missing.h5"], "val": ["val.h5"]}
    cfg = dict(data_root=tmp_path, datasets={"EM": spec}, seed=1, batch_size=1, crop=16)
    with pytest.raises(FileNotFoundError, match="missing.h5"):
        Crops(cfg, True)
    spec["train"] = ["train.h5"]
    with pytest.raises(ValueError, match="SSIM"):
        Crops(cfg, False)
    cfg["crop"] = 32
    assert Crops(cfg, False).manifest["EM/val.h5"]["shape"] == (5, 32, 32)


@pytest.mark.parametrize("alias", ["parent", "symlink", "hardlink"])
def test_no_training_alias_of_a_validation_file(tmp_path, alias, tiny_grids):
    folder = tmp_path / "EM"
    folder.mkdir()
    path = folder / "heldout.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("main", shape=(8, 8, 8), dtype="u1")
    if alias == "symlink":
        (folder / "alias.h5").symlink_to(path)
    elif alias == "hardlink":
        (folder / "alias.h5").hardlink_to(path)
    train_name = "../EM/heldout.h5" if alias == "parent" else "alias.h5"
    spec = {"spacing": FINE, "train": [train_name], "val": [path.name]}
    cfg = dict(data_root=tmp_path, datasets={"EM": spec}, seed=1, batch_size=1, crop=8)
    with pytest.raises(ValueError, match="share one file"):
        Crops(cfg, True)


def test_split_identity_is_checked_across_dataset_groups(tmp_path, tiny_grids):
    datasets = {}
    for group in ("first", "second"):
        folder = tmp_path / group
        folder.mkdir()
        for role in ("train", "val"):
            with h5py.File(folder / f"{role}.h5", "w") as f:
                f.create_dataset("main", shape=(8, 8, 8), dtype="u1")
        datasets[group] = {"spacing": FINE, "train": ["train.h5"], "val": ["val.h5"]}
    datasets["second"]["val"] = ["../first/train.h5"]
    cfg = dict(data_root=tmp_path, datasets=datasets, seed=1, batch_size=1, crop=8)
    with pytest.raises(ValueError, match="share one file"):
        Crops(cfg, False)
