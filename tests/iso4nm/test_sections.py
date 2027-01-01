import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from voxeldit2.iso4nm.datasets import Crops, section_validity
from voxeldit2.iso4nm.datasets.lazy import _orient_crops
from voxeldit2.iso4nm.datasets.sections import screen_crop, severely_damaged
from voxeldit2.iso4nm.losses import flow_loss, rotated_prediction
from voxeldit2.iso4nm.metrics import backprojection, reconstruction_metrics
from voxeldit2.iso4nm.transforms import (
    FINE,
    drop_sections,
    fill_sections,
    match_measurements,
    measured,
    native_shape,
    observed_samples,
)
from voxeldit2.iso4nm.transforms.preview import capture_panel


@pytest.mark.parametrize("as_tensor", [False, True])
def test_contrast_screen_keeps_the_full_crop_cutoff_when_sampled_planes_are_flat(as_tensor):
    patch = np.full((32, 8, 8), 100, dtype=np.uint8)
    raw = torch.from_numpy(patch) if as_tensor else patch
    patch[1::2] = 104
    assert patch.std() == 2 and not screen_crop(raw, 0, None)[0]
    patch[1::2] = 106
    assert patch[::16].std() == 0 and screen_crop(raw, 0, None)[0]
    patch[:10] = 0
    assert not screen_crop(raw, 0, patch.shape)[0]


def test_section_and_volume_cutoffs_include_equality():
    valid = torch.ones(6, 20, 20, dtype=torch.bool)
    valid[0, :10, :10] = False  # 25% in one plane, 5% across the first five planes
    for mask in (valid, valid.numpy().copy()):
        assert not severely_damaged(mask[:5])
        mask[1, 0, 0] = False
        assert severely_damaged(mask[:5]) and not severely_damaged(mask)
        mask[0, 15, 15] = False
        assert severely_damaged(mask)


def test_tensor_retry_keeps_the_second_proposal_and_exact_augmentation_rng(cfg, tmp_path):
    path = tmp_path / "EM/train.h5"
    raw = np.random.default_rng(8).integers(100, 220, (64, 16, 16), dtype=np.uint8)
    # For this seed, index 1 draws z=10 (rejected), 28 (partial gap), then 29 (clean).
    raw[12] = 0
    raw[28, 3:10, 3:10] = 0
    with h5py.File(path, "w") as f:
        f["main"] = raw
    data = Crops(dict(cfg["data"], label_pairs=None, batch_size=2, crop=16, seed=42), True)
    candidates = data.read_candidates(1)
    assert candidates.images[0][2].eq(0).all()
    expected = data[1]
    actual = data.prepare(candidates, "cpu").normalized()
    assert actual.spacing == expected.spacing and actual.observed == expected.observed
    assert actual.section_axes == expected.section_axes
    assert torch.equal(actual.raw, expected.raw)
    assert torch.equal(actual.valid, expected.valid) and actual.valid[1].all()
    assert (~actual.valid[0]).sum() == 49


@pytest.mark.parametrize("shape", [(3, 2, 4), (8, 31, 41)])
def test_byte_mask_matches_float_pooling_at_borders_and_density_threshold(shape):
    image = np.random.default_rng(42).integers(0, 100, shape, dtype=np.uint8)
    dark = torch.from_numpy(image <= 79)
    density = F.avg_pool2d(dark.float(), 5, stride=1, padding=2, count_include_pad=False)
    invalid = dark & (F.max_pool2d(density, 5, stride=1, padding=2) >= 0.8)
    expected = (~invalid).numpy() if invalid.any() else None
    np.testing.assert_array_equal(section_validity(image, 79), expected)


def test_native_detection_distinguishes_local_dropouts_from_isolated_clipping():
    image = np.full((12, 32, 32), 125, dtype=np.uint8)
    image[1, 2, 2] = 0
    assert section_validity(image, 74) is None
    image[4, 8:16, 8:16] = 32
    valid = section_validity(image, 74)
    assert valid[1, 2, 2] and (~valid).sum() == 64
    assert not severely_damaged(valid)
    image[7, :, :28] = 30
    assert np.all(image[7] > 0)
    assert severely_damaged(section_validity(image, 74))
    assert severely_damaged(section_validity(image, 0))
    image[7] = 0
    assert not section_validity(image, 0)[7].any()


def test_crop_filter_is_train_only_and_mask_tracks_all_orientations(tmp_path, tiny_grids):
    folder = tmp_path / "EM"
    folder.mkdir()
    raw = np.random.default_rng(5).integers(100, 151, (8, 16, 16), dtype=np.uint8)
    raw[2, :6, 3:9] = 35
    for role in ("train", "val"):
        path = folder / f"{role}.h5"
        with h5py.File(path, "w") as f:
            f["main"] = raw
        (folder / f"{role}.h5.norm.json").write_text('{"min": 74, "max": 174}')
    spec = {"spacing": [8, 4, 4], "train": ["train.h5"], "val": ["val.h5"]}
    cfg = dict(data_root=tmp_path, datasets={"EM": spec}, seed=42, batch_size=16, crop=16)
    train = Crops(cfg, True)
    for i in range(8):
        batch = train[i]
        assert torch.equal(batch.valid, batch.raw > 0)
        assert (~batch.valid).sum() == 16 * 36
    for role in ("train", "val"):
        with h5py.File(folder / f"{role}.h5", "r+") as f:
            f["main"][3] = 30
    with pytest.raises(ValueError, match="nonblank tissue"):
        train[0]
    batch = Crops(cfg, False)[0]
    assert not batch.valid[:, :, 3].any() and torch.equal(batch.valid, batch.raw > 0)


@pytest.mark.parametrize("partial_only", [True, False])
def test_validation_requires_scorable_covered_targets(tmp_path, tiny_grids, partial_only):
    folder = tmp_path / "EM"
    folder.mkdir()
    raw = np.full((10, 24, 24), 40, dtype=np.uint8)
    if partial_only:
        raw[-1] = 140
    else:
        raw[1::2] = 140
    for split in ("train", "val"):
        with h5py.File(folder / f"{split}.h5", "w") as f:
            f["main"] = raw
    (folder / "val.h5.norm.json").write_text('{"min": 74, "max": 174}')
    spec = {"spacing": [10, 4, 4], "train": ["train.h5"], "val": ["val.h5"]}
    data = Crops(dict(data_root=tmp_path, datasets={"EM": spec}, seed=42, crop=24), False)
    with pytest.raises(ValueError, match="SSIM window"):
        data.check_crops()
    with pytest.raises(ValueError, match="SSIM window"):
        data.prepare(data.read_candidates(0), "cpu")


def test_isotropic_turns_keep_the_physical_section_axis_for_each_crop():
    raw = np.full((5, 5, 5), 0.8, dtype=np.float32)
    raw[2] = 0
    samples = [(raw, raw > 0)] * 16
    axes_seen = set()
    rng = np.random.default_rng(42)
    for _ in range(8):
        views, spacing, observed, axes = _orient_crops(samples, FINE, FINE, rng)
        axes_seen.update(axes)
        images, masks = zip(*views, strict=True)
        x = torch.from_numpy(np.stack(images))[:, None]
        valid = torch.from_numpy(np.stack(masks))[:, None]
        filled, _ = observed_samples(x, spacing, observed, 5, valid, section_axes=axes)
        assert filled.eq(0.8).all()
    assert axes_seen == {0, 1, 2}

    x = torch.full((3, 1, 3, 3, 3), 0.2)
    for axis in range(3):
        x[axis, 0].select(axis, 1).fill_(0.9)
    dropped, indices = drop_sections(x, None, (0, 1, 2), 1, torch.Generator().manual_seed(1))
    assert dropped.eq(0.2).all() and indices.eq(1).all()


def test_real_holes_never_contribute_to_loss_metrics_or_consistency():
    raw = torch.full((1, 1, 8, 8, 8), 0.5)
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid[:, :, 3] = False
    raw[~valid] = 0
    pred = torch.full_like(raw, 0.5, requires_grad=True)

    def predictor(x, t, pitch):
        return pred

    loss, mae, seam, *_ = flow_loss(predictor, raw, FINE, FINE, 8, 4, 8, valid=valid)
    loss.backward()
    assert mae == 0 and pred.grad[~valid].eq(0).all()
    assert torch.isfinite(seam)
    result = reconstruction_metrics({"x": pred.detach()}, raw, FINE, valid)
    assert result["x/mae"] == 0 and result["x/psnr"] == 120
    torch.testing.assert_close(result["x/ssim"], torch.tensor(1.0))
    prior = torch.full_like(raw, 0.7)
    for corrected in (
        match_measurements(prior, raw, FINE, valid=valid),
        backprojection(prior, raw, FINE, valid),
    ):
        torch.testing.assert_close(corrected[valid], raw[valid])
        torch.testing.assert_close(corrected[~valid], prior[~valid])


@pytest.mark.parametrize("has_defect_mask", [False, True])
def test_black_native_targets_are_excluded_even_without_dense_defects(has_defect_mask):
    raw = torch.full((1, 1, 8, 8, 8), 0.5)
    raw[:, :, 1] = 0  # entire section
    raw[:, :, 3, 2, :] = 0  # narrow gap, with healthy tissue in the same section
    raw[:, :, 6, 5, 3] = 0
    valid = None
    keep = raw > 0
    if has_defect_mask:
        valid = torch.ones_like(raw, dtype=torch.bool)
        valid[:, :, 5, 0, 0] = False  # extra nonblack defect
        keep &= valid
    pred = torch.full_like(raw, 0.5)
    pred[:, :, 3, 3, 0] = 0  # a black prediction on healthy tissue must count
    pred[:, :, 3, 3, 1] = 0.25  # check gradients away from the clamp boundary
    pred[~keep] = 0.9
    pred.requires_grad_()
    loss, mae, *_ = flow_loss(lambda *_: pred, raw, FINE, FINE, 8, 4, 9, valid=valid)
    loss.backward()
    expected = 0.75 / keep.sum()
    torch.testing.assert_close(mae, expected)
    assert pred.grad[~keep].eq(0).all() and pred.grad[0, 0, 3, 3, 1] < 0
    metrics = reconstruction_metrics({"pred": pred.detach()}, raw, FINE, valid)
    torch.testing.assert_close(metrics["pred/mae"], expected)


def test_real_black_and_synthetic_gap_have_opposite_supervision_in_one_crop():
    spacing = (8, 4, 4)
    raw = torch.full((1, 1, 4, 8, 8), 0.5)
    raw[:, :, 0] = 0
    raw[:, :, 2] = 0.75  # only interior section with two intact neighbours
    valid = raw > 0
    pred = torch.full((1, 1, 8, 8, 8), 0.5, requires_grad=True)
    loss, mae, _, _, rate = flow_loss(
        lambda *_: pred, raw, spacing, spacing, 8, 8, 11, valid=valid, section_dropout=1
    )
    loss.backward()
    assert rate == 1
    torch.testing.assert_close(mae, torch.tensor(0.25 / 3))
    assert pred.grad[:, :, :2].eq(0).all()
    assert pred.grad[:, :, 4:6].lt(0).all()


def test_all_black_targets_give_finite_zero_loss_and_gradient():
    raw = torch.zeros(1, 1, 8, 8, 8)
    pred = torch.rand_like(raw, requires_grad=True)
    loss, mae, *_ = flow_loss(lambda *_: pred, raw, FINE, FINE, 8, 4, 23)
    loss.backward()
    assert loss == mae == 0 and pred.grad.eq(0).all()


def test_partial_observation_not_used_for_correction_or_as_hidden_detail():
    raw = torch.full((1, 1, 8, 8, 8), 0.5)
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid[0, 0, 3, 1, 2] = False
    raw[0, 0, 3, 1, 2:4] = 0.1
    samples, mask = observed_samples(raw, FINE, (4, 4, 8), 8, valid)
    assert (~mask).sum() == 1 and not mask[0, 0, 3, 1, 1]
    assert samples.eq(0.5).all()
    raw[0, 0, 3, 1, 2:4] = 0.9
    other, _ = observed_samples(raw, FINE, (4, 4, 8), 8, valid)
    torch.testing.assert_close(other, samples)


def test_fractional_grid_holes_do_not_force_an_implicit_zero_measurement():
    pitch = (30, 6, 6)
    raw = torch.full((1, 1, *native_shape(60, pitch)), 0.5)
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid[:, :, 3] = False
    raw[~valid] = 0
    pred = torch.full((1, 1, 60, 60, 60), 0.6)
    corrected = match_measurements(pred, raw, pitch, valid=valid)
    projected, _ = measured(corrected, raw, pitch)
    torch.testing.assert_close(projected[valid], raw[valid])
    torch.testing.assert_close(projected[~valid], torch.full_like(projected[~valid], 0.6))


def test_interpolation_uses_valid_neighbours_and_never_wraps():
    samples = torch.tensor([0, 0.2, 0, 0, 0, 0.8, 0]).view(7, 1, 1)
    filled = fill_sections(samples, samples != 0)
    torch.testing.assert_close(filled.flatten(), torch.tensor([0.2, 0.2, 0.2, 0.5, 0.8, 0.8, 0.8]))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_synthetic_gap_uses_only_clean_neighbours_and_preserves_target(axis):
    shape = [6, 6, 6]
    shape[axis] = 3
    spacing = tuple(8 if i == axis else 4 for i in range(3))
    raw = torch.full((2, 1, *shape), 0.5)
    raw.select(axis + 2, 1).fill_(0.9)
    original = raw.clone()
    inputs = []

    def capture(x1, state, pred, t, dropped):
        assert t.eq(1).all() and dropped.eq(1).all()
        torch.testing.assert_close(state, x1)
        inputs.append(x1)

    def run(target):
        return flow_loss(
            lambda x, t, pitch: x,
            target,
            spacing,
            spacing,
            6,
            2,
            19,
            section_axes=axis,
            section_dropout=1,
            on_prediction=capture,
        )

    _, error, _, _, rate = run(raw)
    assert rate == 1 and error > 0.1 and torch.equal(raw, original)
    run(torch.full_like(raw, 0.5))
    torch.testing.assert_close(inputs[0], inputs[1])
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid.select(axis + 2, 1).fill_(False)
    unchanged, dropped = drop_sections(raw, valid, axis, 1, torch.Generator().manual_seed(1))
    assert dropped.eq(-1).all() and torch.equal(unchanged, raw)


@pytest.mark.parametrize("plane,axes", [(0, (2, 4)), (1, (2, 3)), (2, (3, 4))])
def test_quarter_turn_inverts_exactly_and_permutes_physical_pitch(plane, axes):
    x = torch.arange(512.0).view(1, 1, 8, 8, 8)
    spacing = (40, 4, 8)

    def identity(rotated, pitch):
        assert not torch.is_grad_enabled()
        assert torch.equal(rotated, torch.rot90(x, 1, axes))
        expected = list(spacing)
        i, j = (a - 2 for a in axes)
        expected[i], expected[j] = expected[j], expected[i]
        assert pitch == tuple(expected)
        return rotated

    assert torch.equal(rotated_prediction(identity, x, spacing, plane), x)


def test_rotation_compares_the_same_noisy_state_and_contributes_gradients():
    raw = torch.full((2, 1, 4, 8, 8), 0.5)
    bias = torch.tensor(0.1, requires_grad=True)
    calls = []

    def biased(state, t, pitch):
        calls.append((state, t, pitch, torch.is_grad_enabled()))
        return state + bias * (pitch[0] == 8)

    def run(weight):
        return flow_loss(biased, raw, (8, 4, 4), (8, 8, 4), 8, 4, 12, rotation_weight=weight)

    base = run(0)[0]
    calls.clear()
    loss, _, _, rotation, _ = run(0.01)
    (turned, t1, pitch, grad), (state, t2, _, main_grad) = calls
    assert not grad and main_grad and pitch == (4, 8, 8)
    torch.testing.assert_close(turned, torch.rot90(state[:1], 1, (2, 4)))
    torch.testing.assert_close(t1, t2[:1])
    torch.testing.assert_close(rotation, bias.detach())
    torch.testing.assert_close(loss - base, 0.01 * rotation)
    torch.testing.assert_close(torch.autograd.grad(loss - base, bias)[0], torch.tensor(0.01))


def test_panels_distinguish_real_exclusions_from_input_only_gaps():
    x = torch.ones(1, 1, 8, 8, 8)
    valid = x.bool()
    valid[:, :, 4] = False
    rows = capture_panel(x, FINE, FINE, x, x, state=x, t=torch.ones(1), dropped=2, valid=valid)
    assert rows[0][0] == "Synthetic gap Z=2"
    assert rows[-1][:2] == ("Valid targets", "Black = excluded")
    assert rows[-1][2][:, :8].eq(0).all() and rows[-2][2].eq(255).all()


def test_reconstruction_weights_scale_each_term_and_match_joint_defaults():
    raw = torch.rand((2, 1, 4, 8, 8), generator=torch.Generator().manual_seed(0))

    def model(state, t, pitch):
        return 0.9 * state + 0.01

    def run(**weights):
        return flow_loss(model, raw, (8, 4, 4), (8, 8, 4), 8, 4, 12, **weights)[0]

    unit = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    mse, mae, seam = (run(mse_weight=a, mae_weight=b, seam_weight=c) for a, b, c in unit)
    assert min(mse, mae, seam) > 0
    torch.testing.assert_close(run(), mse + mae + 0.2 * seam)
    torch.testing.assert_close(
        run(mse_weight=2, mae_weight=3, seam_weight=5), 2 * mse + 3 * mae + 5 * seam
    )
