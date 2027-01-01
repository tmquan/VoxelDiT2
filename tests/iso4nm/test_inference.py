import math
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from voxeldit2 import VoxelDiT2, inference
from voxeldit2.iso4nm.datasets import raw_spacing
from voxeldit2.iso4nm.inference import predict_volume, reconstruct
from voxeldit2.iso4nm.inference.predict import tile_layout
from voxeldit2.iso4nm.transforms import (
    FINE,
    clean_lift,
    grid_shape,
    match_measurements,
    measured,
    native_shape,
    observation,
    resample,
)


def test_euler_time_direction():
    times = []

    def oracle(state, t, spacing):
        times.append(t)
        return torch.full_like(state, 0.25)

    x = torch.ones(1, 1, 4, 4, 4)
    torch.testing.assert_close(reconstruct(oracle, x, FINE, 4), x * 0.25)
    assert times == [1, 0.75, 0.5, 0.25]
    with pytest.raises(ValueError):
        reconstruct(oracle, x, FINE, 0)


@pytest.mark.parametrize("spacing", [(40, 4, 4), (30, 6, 6)])
def test_every_reverse_step_matches_the_measured_training_path(spacing):
    side = 80
    shape = native_shape(side, spacing)
    planes = torch.arange(shape[0]).remainder(2).float()
    if spacing[0] == 30:
        planes = 0.1 + planes * 0.8
    raw = planes.view(1, 1, -1, 1, 1).expand(1, 1, *shape)
    clean = clean_lift(raw, spacing, side)
    observed = (spacing[0], spacing[0], spacing[2])
    x1 = observation(raw, spacing, observed, side)
    times = []

    def oracle(state, t, pitch):
        assert pitch == observed
        times.append(t)
        torch.testing.assert_close(state, torch.lerp(clean, x1, t))
        projected, target = measured(state, raw, spacing)
        baseline, _ = measured(x1, raw, spacing)
        torch.testing.assert_close(projected, torch.lerp(target, baseline, t))
        return clean

    torch.testing.assert_close(reconstruct(oracle, x1, observed, 4), clean)
    assert times == [1, 0.75, 0.5, 0.25]


def test_every_reverse_estimate_is_bounded_before_blending():
    def too_bright(state, t, spacing):
        assert state.amin() >= 0 and state.amax() <= 1
        return torch.full_like(state, 5.0)

    x = torch.ones(1, 1, 4, 4, 4)
    torch.testing.assert_close(reconstruct(too_bright, x, FINE, 4), x)


def test_production_tile_sizes():
    assert tile_layout(240, 16, True) == (192, 24)
    assert tile_layout(480, 16, True) == (384, 48)
    with pytest.raises(ValueError, match="240 or 480"):
        tile_layout(256, 16, True)


def test_inference_rejects_unsupported_checkpoint_grid_before_export(tmp_path, monkeypatch, fit):
    fit()
    checkpoint = tmp_path / "run" / "best.ckpt"
    saved = torch.load(checkpoint, weights_only=True)
    saved["hyper_parameters"]["crop"] = 256
    torch.save(saved, checkpoint)
    monkeypatch.setattr(
        "sys.argv", ["inference", "input.h5", "out.h5", "--checkpoint", str(checkpoint)]
    )
    with pytest.raises(ValueError, match="240 or 480"):
        inference.main()


@pytest.mark.parametrize("flags", [[], ["--segmentation"]])
def test_inference_prefers_best_but_accepts_last_and_explicit_checkpoints(
    tmp_path, monkeypatch, flags
):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "outputs" / "joint_scratch"
    run.mkdir(parents=True)
    args = ["inference", "input.h5", "out.h5", *flags]
    monkeypatch.setattr("sys.argv", args)

    def record(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(inference, "load_model", record)
    with pytest.raises(FileNotFoundError, match="outputs/joint_scratch/last.ckpt"):
        inference.main()
    (run / "best.ckpt").touch()
    with pytest.raises(FileNotFoundError, match="outputs/joint_scratch/best.ckpt"):
        inference.main()
    args.extend(["--checkpoint", "chosen.ckpt"])
    with pytest.raises(FileNotFoundError, match="chosen.ckpt"):
        inference.main()


def test_non_native_weights_are_rejected_before_deserialization(tmp_path):
    path = tmp_path / "best.pt"
    path.write_bytes(b"untouched")
    with pytest.raises(ValueError, match="native joint"):
        inference.load_model(path)
    assert path.read_bytes() == b"untouched"


def test_decimal_pitch_preserves_exact_boundaries_in_tiles_and_registration(tmp_path, tiny_grids):
    src, dst = tmp_path / "input.h5", tmp_path / "out.h5"
    spacing = (4.4, 4, 4)
    with h5py.File(src, "w") as f:
        data = f.create_dataset("main", data=np.full((100, 8, 8), 128, dtype=np.uint8))
        data.attrs["cropped_region_offset_zyx"] = (10, 0, 0)
        data.attrs["cropped_region_shape_zyx"] = (90, 8, 8)
    predict_volume(VoxelDiT2(4, 16, 1, 2), src, dst, 32, spacing)
    with h5py.File(dst, "r") as f:
        output = f["main"]
        assert output.shape == (110, 8, 8)
        assert tuple(output.attrs["cropped_region_offset_zyx"]) == (11, 0, 0)
        assert tuple(output.attrs["cropped_region_shape_zyx"]) == (99, 8, 8)
        np.testing.assert_array_equal(output[:], 128)
    assert native_shape(110, spacing, cover=False) == (100, 110, 110)
    assert grid_shape((100, 8, 8), (4.400001, 4, 4), FINE) == (111, 8, 8)


def test_physical_average_rejects_cells_without_coverage():
    with pytest.raises(ValueError, match="no overlap"):
        resample(torch.ones(4, 4, 4), FINE, (8, 4, 4), (3, 4, 4))


@pytest.mark.parametrize("spacing", [(30, 6, 6), (40, 4, 4), (40, 8, 8)])
def test_overlap_save_preserves_phase_and_protects_files(tmp_path, tiny_grids, spacing):
    src, dst = tmp_path / "input.h5", tmp_path / "out.h5"
    data = np.random.default_rng(9).integers(0, 256, (7, 35, 41), dtype=np.uint8)
    with h5py.File(src, "w") as f:
        raw = f.create_dataset("main", data=data)
        raw.attrs["resolution_zyx_nm"] = spacing
        with pytest.raises(ValueError, match="conflicts"):
            raw_spacing(raw, FINE)
        raw.attrs["complete"] = False
        with pytest.raises(ValueError, match="incomplete"):
            raw_spacing(raw)
        raw.attrs["complete"] = True
    model = VoxelDiT2(8, 32, 1, 4)
    predict_volume(model, src, dst, 48)
    # A zero-residual model must match a single untiled correction, including the tails.
    samples = torch.from_numpy(data).float() / 255
    shape = tuple(math.ceil(n * s / 4) for n, s in zip(data.shape, spacing, strict=True))
    interpolated = resample(samples, spacing, FINE, shape)
    expected = match_measurements(interpolated, samples, spacing) * 255
    with h5py.File(dst, "r") as f:
        assert f["main"].attrs["complete"]
        assert f["main"].attrs["diffusion_steps"] == 1
        assert f["main"].attrs["measurement_consistency"]
        assert tuple(f["main"].attrs["resolution_zyx_nm"]) == FINE
        assert tuple(f["main"].attrs["normalization_bounds"]) == (0, 255)
        np.testing.assert_allclose(f["main"][:], expected.numpy(), atol=0.501)
    with pytest.raises(FileExistsError):
        predict_volume(model, src, dst, 48)


@pytest.mark.parametrize("encode", [str, np.bytes_], ids=["text", "fixed-bytes"])
@pytest.mark.parametrize(
    "orientation, origin, step",
    [
        ("z reversed", (1020, 120, 60), (-4, 4, 4)),
        ("z, y, x reversed (matches native)", (1020, 168, 108), (-4, -4, -4)),
    ],
)
def test_registration_and_native_crop_survive_export(
    tmp_path, orientation, origin, step, encode, tiny_grids
):
    src, dst = tmp_path / "input.h5", tmp_path / "out.h5"
    box = "x 10-18, y 20-28, z 30-33"
    with h5py.File(src, "w") as f:
        d = f.create_dataset("main", shape=(4, 8, 8), dtype="u1")
        d.attrs["orientation"] = encode(orientation)
        d.attrs["cc_box_xyz"] = encode(box)
        d.attrs["voxel_size_nm_zyx"] = (30, 6, 6)
        d.attrs["source"] = encode("native")
        d.attrs["cropped_region_offset_zyx"] = (1, 1, 1)
        d.attrs["cropped_region_shape_zyx"] = (1, 2, 2)
    predict_volume(VoxelDiT2(8, 32, 1, 4), src, dst, 32)
    with h5py.File(dst, "r") as f:
        attrs = f["main"].attrs
        assert attrs["orientation"] == orientation and attrs["source"] == "native"
        assert attrs["source_cc_box_xyz"] == box
        assert tuple(attrs["source_shape_zyx"]) == (4, 8, 8)
        assert tuple(attrs["origin_zyx_nm"]) == origin
        assert tuple(attrs["voxel_step_zyx_nm"]) == step
        assert tuple(attrs["source_cropped_region_offset_zyx"]) == (1, 1, 1)
        assert tuple(attrs["source_cropped_region_shape_zyx"]) == (1, 2, 2)
        assert tuple(attrs["cropped_region_offset_zyx"]) == (7, 1, 1)
        assert tuple(attrs["cropped_region_shape_zyx"]) == (8, 4, 4)


@pytest.mark.parametrize("side", [32, 48, 64])
def test_small_ar_tiles_cannot_silently_shift_coarse_patches(side, tiny_grids):
    with pytest.raises(ValueError, match="64-voxel patch period"):
        tile_layout(side, 16, True)


def test_small_single_volume_needs_no_overlap(tmp_path, tiny_grids):
    model = VoxelDiT2(16, 32, 1, 4, ar=True)
    src, dst = tmp_path / "input.h5", tmp_path / "out.h5"
    with h5py.File(src, "w") as f:
        f["main"] = np.full((16, 16, 32), 128, np.uint8)
    predict_volume(model, src, dst, 32, FINE)
    with h5py.File(dst, "r") as f:
        np.testing.assert_array_equal(f["main"][:], 128)
    with pytest.raises(ValueError, match="Overlapping tiles"):
        predict_volume(model, src, tmp_path / "reject.h5", 16, FINE)
    assert not (tmp_path / "reject.h5").exists()


def test_tiled_export_fills_dark_sections_and_does_not_project_them_back(tmp_path, tiny_grids):
    src, dst = tmp_path / "raw.h5", tmp_path / "out.h5"
    data = np.full((15, 8, 8), 124, np.uint8)
    data[6] = 30  # first section at a tile write boundary
    with h5py.File(src, "w") as f:
        f["main"] = data
    (tmp_path / "raw.h5.norm.json").write_text('{"min": 74, "max": 174}')
    model = VoxelDiT2(4, 32, 1, 4, ar=False)
    with torch.no_grad():
        model.out.bias.fill_(0.2)  # +0.1 normalized intensity before consistency
    predict_volume(model, src, dst, 16, (8, 4, 4))
    with h5py.File(dst, "r") as f:
        assert f["main"].attrs["section_masking"]
        expected = np.full((30, 8, 8), 124, np.uint8)
        expected[12:14] = 134  # only the unknown section retains the model correction
        np.testing.assert_array_equal(f["main"][:], expected)
    with h5py.File(src, "r") as f:
        np.testing.assert_array_equal(f["main"][:], data)


def test_nonzero_patch_bias_keeps_phase_between_tiles(tmp_path, tiny_grids):
    model = VoxelDiT2(4, 32, 1, 4, ar=True)
    with torch.no_grad():
        pattern = torch.tensor([0.0, 0.1, 0.0, -0.1])
        model.out.bias.copy_(pattern.repeat(model.window**3 // 4))
    src, dst = tmp_path / "input.h5", tmp_path / "out.h5"
    with h5py.File(src, "w") as f:
        f["main"] = np.full((10, 10, 12), 128, np.uint8)
    predict_volume(model, src, dst, 24, (4, 4, 16))
    with h5py.File(dst, "r") as f:
        line = f["main"][0, 0]
        assert np.ptp(line) > 0
        np.testing.assert_array_equal(line[:16], line[16:32])
        np.testing.assert_allclose(line.reshape(-1, 4).mean(1), 128, atol=0.5)


@pytest.mark.parametrize("batch, channels", [(1, 2), (2, 1)])
def test_export_rejects_extra_channels_or_samples(tmp_path, tiny_grids, batch, channels):
    src, dst = tmp_path / "input.h5", tmp_path / "out.h5"
    with h5py.File(src, "w") as f:
        f["main"] = np.full((16, 16, 16), 128, np.uint8)
    model = VoxelDiT2(4, 32, 1, 4)
    model.register_forward_hook(lambda _, args, out: out.expand(batch, channels, -1, -1, -1))
    with pytest.raises(ValueError, match="Prediction shape"):
        predict_volume(model, src, dst, 16, FINE, steps=2)
    assert list(tmp_path.iterdir()) == [src]


def test_failed_export_does_not_publish_output(tmp_path, monkeypatch, tiny_grids):
    src, dst = tmp_path / "input.h5", tmp_path / "out.h5"
    with h5py.File(src, "w") as f:
        f["main"] = np.full((16, 16, 16), 128, np.uint8)
    model = VoxelDiT2(4, 32, 1, 4)
    with monkeypatch.context() as m:
        m.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=16**3))
        with pytest.raises(OSError, match="available"):
            predict_volume(model, src, dst, 16, FINE)
    assert not dst.exists()
    with torch.no_grad():
        model.out.bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        predict_volume(model, src, dst, 16, FINE)
    assert list(tmp_path.iterdir()) == [src]
