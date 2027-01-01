"""Physical alignment, probability averaging and reconstruction-only correction."""

import math

import h5py
import numpy as np
import pytest
import torch

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.inference import four_origins, predict_volume
from voxeldit2.iso4nm.losses import segmentation_loss
from voxeldit2.iso4nm.metrics import evaluate_view
from voxeldit2.iso4nm.metrics.artifacts import ArtifactMetrics
from voxeldit2.iso4nm.transforms import (
    FINE,
    grid_shape,
    match_measurements,
    measurement_error,
    resample,
    smooth_residuals,
)
from voxeldit2.train import main


def test_complete_trajectories_average_aligned_t1_probabilities_with_actual_coverage():
    offsets = [(0, 0, 0), (8, 8, 8), (3, 5, 11), (11, 13, 3)]
    values = [-5.0, -2.0, 1.0, 2.0]
    full = torch.rand(1, 1, 43, 45, 43)
    times = []

    def oracle(x, t, pitch, *, return_segmentation=False):
        i = len(times) // 3
        times.append(t)
        assert return_segmentation == (t == 1)
        if return_segmentation:
            z, y, w = offsets[i]
            assert torch.equal(x, full[..., z : z + 32, y : y + 32, w : w + 32])
            field = torch.full_like(x, values[i])
            return x, torch.cat((field, -field), dim=1)
        return x

    oracle.patch = 16
    pred, scores = four_origins(oracle, full, FINE, 3, side=32, return_segmentation=True)
    assert times == [1, 2 / 3, 1 / 3] * 4
    torch.testing.assert_close(pred, full[..., :32, :32, :32])
    expected = torch.tensor(values).sigmoid()
    torch.testing.assert_close(scores[0, 0, 0, 0, 0], expected[0])
    torch.testing.assert_close(scores[0, 0, 8, 8, 8], expected[:2].mean())
    torch.testing.assert_close(scores[0, 0, -1, -1, -1], expected.mean())
    torch.testing.assert_close(scores.sum(1), torch.ones_like(pred[:, 0]))
    valid = torch.ones_like(pred, dtype=torch.bool)
    stats = segmentation_loss(scores, scores, FINE, valid, probabilities=True)
    assert stats.scores[1] == 0  # no second sigmoid


def test_four_origins_cancel_periodic_bias_without_wrapping_the_edges():
    def biased(x, t, spacing):
        return x + (torch.arange(x.size(-1)) % 4 - 1.5) * 0.1

    biased.patch = 4
    x = torch.full((1, 1, 16, 16, 16), 0.5)
    avg = four_origins(biased, x, FINE)
    torch.testing.assert_close(avg[..., 3:, 3:, 3:], x[..., 3:, 3:, 3:])
    assert avg[0, 0, 0, 0, 0].item() == pytest.approx(0.35)


@pytest.mark.parametrize("pitch", [(30, 6, 6), (40, 8, 8)])
def test_real_context_preserves_coordinates_through_joint_tiled_export(
    tiny_grids, tmp_path, monkeypatch, pitch
):
    src, dst = tmp_path / "em.h5", tmp_path / "maps.h5"
    pixels = np.random.default_rng(6).integers(90, 180, (5, 12, 13), dtype=np.uint8)
    with h5py.File(src, "w") as f:
        f["main"] = pixels
        f["main"].attrs["origin_zyx_nm"] = (100, 200, 300)
    model = VoxelDiT2(4, 16, 1, 2, ar=False)

    def identity(x, t, spacing, *, return_segmentation=False):
        if return_segmentation:
            return x, torch.cat((x, -x), dim=1)
        return x

    monkeypatch.setattr(model, "forward", identity)
    predict_volume(model, src, dst, 16, pitch, segmentation=True, origins=4, smooth_correction=True)
    raw = torch.from_numpy(pixels).float() / 255
    lifted = resample(raw, pitch, FINE, grid_shape(raw.shape, pitch, FINE))
    with h5py.File(dst, "r") as f:
        for field in f.values():
            assert field.attrs["origins"] == 4 and field.attrs["complete"]
            assert tuple(field.attrs["origin_zyx_nm"]) == (100, 200, 300)
            assert field.shape == lifted.shape
        assert f["main"].attrs["smooth_correction"]
        assert not f["medial"].attrs["measurement_consistency"]
        np.testing.assert_allclose(f["foreground"][:], 255 * lifted.sigmoid(), atol=0.501)
        np.testing.assert_allclose(f["medial"][:], 255 * (-lifted).sigmoid(), atol=0.501)


def test_smooth_updates_invert_fractional_offsets_before_constraint():
    pitch, offset, shape = (30, 6, 6), (-6, -2, -4), (31, 18, 21)
    axes = list(zip(shape, pitch, offset, strict=True))
    cells = tuple(math.ceil((4 * n - start) / s) for n, s, start in axes)
    full = tuple(slice(1, math.floor((4 * n - start) / s)) for n, s, start in axes)
    samples = 0.45 + 0.1 * torch.rand(cells)
    pred = torch.full(shape, 0.5)
    expected = pred
    for _ in range(3):
        err = samples - resample(expected, FINE, pitch, cells, offset)
        expected = expected + resample(err, pitch, FINE, shape, (6, 2, 4))
    smoothed = smooth_residuals(pred, samples, pitch, offset)
    torch.testing.assert_close(smoothed, expected)
    corrected = match_measurements(smoothed, samples, pitch, offset)
    projected = resample(corrected, FINE, pitch, cells, offset)
    torch.testing.assert_close(projected[full], samples[full])


def test_interpolated_updates_reduce_cell_jumps_and_leave_real_holes_alone():
    pitch = (4, 4, 16)
    samples = torch.linspace(0.2, 0.8, 8).reshape(1, 1, 8)
    prior = torch.full((1, 1, 32), 0.5)
    direct = match_measurements(prior, samples, pitch)
    estimate = smooth_residuals(prior, samples, pitch)
    corrected = match_measurements(estimate, samples, pitch)
    assert corrected.diff().abs().amax() < direct.diff().abs().amax()
    assert measurement_error(corrected, samples, pitch).abs().max() < 1e-6
    valid = torch.ones_like(samples, dtype=torch.bool)
    valid[..., 1] = False
    a = smooth_residuals(prior, samples, pitch, valid=valid)
    b = smooth_residuals(prior, samples.masked_fill(~valid, 0), pitch, valid=valid)
    assert torch.equal(a, b)
    corrected = match_measurements(a, samples, pitch, valid=valid)
    assert torch.equal(corrected[..., 4:8], prior[..., 4:8])


def test_ensemble_synthetic_correction_never_sees_undegraded_measurements():
    def oracle(x, t, pitch):
        return x

    oracle.patch = 4
    raw = torch.full((1, 1, 16, 16, 16), 0.5)
    raw[..., ::2] -= 0.25
    raw[..., 1::2] += 0.25
    metrics, _, image = evaluate_view(
        oracle,
        raw,
        FINE,
        (4, 4, 8),
        None,
        side=16,
        steps=1,
        view=0,
        origins=4,
        smooth_correction=True,
    )
    assert image.eq(0.5).all() and metrics["corrected/mae"] == 0.25


def test_artifact_metrics_distinguish_patch_phase_and_measurement_faces():
    stats = ArtifactMetrics(4, "cpu")
    ramp = torch.arange(16).float().expand(1, 1, 16, 16, 16)
    valid = torch.ones_like(ramp, dtype=torch.bool)
    stats.gradients("model", ramp, valid, (4, 4, 8))
    stats.gradients("corrected", ramp + 2 * (ramp // 4), valid, (4, 4, 8))
    stats.boundary(ramp, ramp, valid)
    result = stats.means(stats.totals)
    assert result["model/phase_cv_x"] == 0
    assert result["model/cell_jump_x"] == 1
    assert "model/cell_jump_z" not in result
    assert result["corrected/phase_cv_x"] > 0
    assert result["corrected/cell_jump_x"] > 1
    assert result["foreground/boundary_f1"] == 1
    assert not any(k.startswith("medial") for k in result)


def test_standalone_validation_can_toggle_inference_without_changing_fit(
    cfg, tmp_path, fit, capsys
):
    fit(steps=2)
    run = tmp_path / "run"
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    settings = dict(origins=4, smooth_correction=True, artifact_metrics=True)
    with pytest.raises(ValueError, match="validate"):
        main({"fit": {**cfg, **settings}})
    result = main({"validate": {**cfg, **settings, "ckpt_path": str(run / "best.ckpt")}})
    metrics = result.trainer.callback_metrics
    for key in (
        "model/phase_cv_z",
        "corrected/mean_gradient_x",
        "foreground/shift_mae",
        "medial/phase_cv_y",
        "foreground/boundary_f1",
        "native_input/shift_mae",
    ):
        assert torch.isfinite(metrics[f"val/EM/{key}"])
    assert "four origins, three smooth updates" in capsys.readouterr().out
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before
