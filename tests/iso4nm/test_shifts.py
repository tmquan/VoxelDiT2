"""Translation probes compare aligned, supported voxels without circular padding."""

from types import SimpleNamespace

import pytest
import torch

from voxeldit2.iso4nm.losses import flow_loss
from voxeldit2.iso4nm.losses.segmentation import segmentation_shift
from voxeldit2.iso4nm.modules import VoxelDiT2Module
from voxeldit2.iso4nm.transforms import FINE, grid_validity
from voxeldit2.iso4nm.transforms.shifts import overlap_slices, random_shift, shifted_crop


def test_shift_seed_is_independent_and_covers_odd_and_even_positions():
    shifts = [random_shift(16, i) for i in range(32)]
    assert shifts == [random_shift(16, i) for i in range(32)]
    values = {d for shift in shifts for d in shift}
    assert all(0 < abs(d) < 16 for d in values)
    assert {d % 2 for d in values} == {0, 1} and min(values) < 0 < max(values)


def test_signed_shift_has_no_wraparound_or_out_of_bounds_support():
    x = torch.arange(8**3).float().reshape(1, 1, 8, 8, 8)
    offset = (1, -2, 3)
    moved = shifted_crop(x, offset)
    here, there = overlap_slices(offset)
    assert torch.equal(x[here], moved[there])
    assert moved[0, 0, 0, 0, 0] == x[0, 0, 1, 0, 3]
    assert moved[0, 0, -1, -1, -1] == x[0, 0, -1, 5, -1]
    with pytest.raises(ValueError, match="overlap"):
        shifted_crop(x, (8, 0, 0))


@pytest.mark.parametrize("paired", [False, True])
def test_probe_reuses_flow_sampling_and_only_the_first_crop(paired):
    raw = torch.rand(2, 1, 4, 8, 8)
    pitch, offset = (8, 4, 4), (1, 2, -3)
    calls = []

    def identity(x, t, spacing, *, return_segmentation=False):
        calls.append((x, t, spacing, torch.is_grad_enabled(), return_segmentation))
        if return_segmentation:
            return x, torch.cat((x, -x), dim=1)
        return x

    def run(shift):
        support = torch.ones(1, 2, 4, 8, 8, dtype=torch.bool) if paired and shift else None
        result = flow_loss(
            identity,
            raw,
            pitch,
            pitch,
            8,
            4,
            42,
            section_dropout=float(paired),
            return_segmentation=paired,
            shift=shift,
            shift_support=support,
        )
        return result[0] if paired else result

    baseline = run(None)
    result = run(offset)
    assert len(calls) == 3
    (base, time, *_), (moved, mt, mp, grad, heads), (state, t, sp, main_grad, _) = calls
    assert torch.equal(base, state) and torch.equal(time, t)
    assert not grad and main_grad and mp == sp == pitch and heads == paired
    assert torch.equal(moved, shifted_crop(state[:1], offset)) and torch.equal(mt, t[:1])
    if paired:
        assert t.eq(1).all() and result[4] == 1
    torch.testing.assert_close(result[:5], baseline)
    errors, counts = result[-1]
    torch.testing.assert_close(errors, torch.zeros(3))
    assert counts.tolist() == [1, paired, paired]


def test_shift_gradients_exclude_padding_defects_and_missing_heads():
    raw = torch.full((1, 1, 8, 8, 8), 0.4)
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid[:, :, 2] = False
    raw[:, :, 3] = 0
    support = torch.zeros(1, 2, 8, 8, 8, dtype=torch.bool)
    support[:, 0, :5] = True
    field = torch.full((1, 3, 8, 8, 8), 0.3, requires_grad=True)

    def predictor(x, t, pitch, *, return_segmentation):
        y = field if torch.is_grad_enabled() else torch.zeros_like(field)
        return y[:, :1], y[:, 1:]

    def probe():
        result, _ = flow_loss(
            predictor,
            raw,
            FINE,
            FINE,
            8,
            4,
            42,
            valid=valid,
            return_segmentation=True,
            shift=(1, 0, 0),
            shift_support=support,
        )
        return result[-1]

    errors, counts = probe()
    assert counts.tolist() == [1, 1, 0]
    assert errors[0].item() == pytest.approx(0.3)
    assert errors[1].item() == pytest.approx(torch.sigmoid(torch.tensor(0.3)).item() - 0.5)
    errors.sum().backward()
    assert field.grad[:, :, (0, 2, 3)].eq(0).all()
    assert field.grad[:, 0, 5:].gt(0).all() and field.grad[:, 1, 5:].eq(0).all()
    assert field.grad[:, 1, 4].gt(0).all() and field.grad[:, 2].eq(0).all()
    valid.zero_()
    empty = probe()
    assert empty.eq(0).all() and torch.autograd.grad(empty.sum(), field)[0].eq(0).all()


@pytest.mark.parametrize(
    "pitch,native,expected",
    [
        (8, [0, 1, 0], [0, 0, 1, 1, 0, 0]),
        (6, [1, 0, 1], [1, 0, 0, 0]),
        (6, [1, 1, 1], [1, 1, 1, 0]),
        (40, [0, 1], [0] * 16),
        (40, [1, 1], [1] * 10 + [0] * 6),
    ],
)
def test_fine_support_uses_physical_overlap_and_excludes_partial_cells(pitch, native, expected):
    mask = torch.tensor(native, dtype=torch.bool).view(1, 1, -1)
    keep = grid_validity(mask, (4, 4, pitch), FINE, (1, 1, len(expected)))
    assert keep.flatten().tolist() == expected


def test_sparse_label_shift_supervises_only_overlapping_fine_voxels():
    logits = torch.ones(1, 2, 6, 6, 6, requires_grad=True)
    mask = torch.zeros(1, 2, 6, 6, 3, dtype=torch.bool)
    mask[:, 0, ..., 1] = True
    loss, counts = segmentation_shift(logits, torch.zeros_like(logits), (1, 0, 0), mask, (4, 4, 8))
    assert counts.tolist() == [1, 0]
    loss.sum().backward()
    expected = torch.zeros_like(logits, dtype=torch.bool)
    expected[:, 0, 1:, :, 2:4] = True
    assert torch.equal(logits.grad > 0, expected)


def test_shift_weights_use_global_probe_counts_not_batch_or_label_counts(cfg):
    module = VoxelDiT2Module(**cfg["model"])
    left = torch.tensor([[0.2, 0.3, 0.0], [1, 1, 0]], requires_grad=True)
    right = torch.tensor([[0.6, 0.0, 0.0], [1, 0, 0]], requires_grad=True)
    total = (left + right).detach()
    module.trainer = SimpleNamespace(
        world_size=2, strategy=SimpleNamespace(reduce=lambda x, reduce_op: total)
    )
    a, metrics = module._shift_loss(left)
    b, other = module._shift_loss(right)
    assert metrics == other and set(metrics) == {
        "train/reconstruction_shift_mae",
        "train/foreground_shift_mae",
    }
    mean = (a + b) / 2
    assert mean.item() == pytest.approx(0.4 * 0.1 + 0.3 * 0.05)
    mean.backward()
    torch.testing.assert_close(left.grad[0, :2], torch.tensor([0.05, 0.05]))
