"""Native supervision, mixed-rank normalization and the shared t=1 forward pass."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.losses import SegmentationStats, flow_loss, segmentation_loss
from voxeldit2.iso4nm.losses.segmentation import face_seams
from voxeldit2.iso4nm.metrics import evaluate_view
from voxeldit2.iso4nm.modules import VoxelDiT2CPTModule
from voxeldit2.iso4nm.transforms import FINE, native_shape, target_validity


def test_sigmoid_precedes_native_mean_with_physical_overlap_and_gradients():
    spacing = (30, 6, 6)
    shape = native_shape(16, spacing)
    logits = torch.zeros(1, 2, 16, 16, 16)
    logits[:, 0, :7] = -4
    logits[:, 0, 7] = 3
    logits.requires_grad_()
    targets = torch.ones(1, 2, *shape, dtype=torch.float16)
    valid = torch.ones_like(targets[:, :1], dtype=torch.bool)
    preview = []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        stats = segmentation_loss(
            logits, targets, spacing, valid, on_prediction=lambda *args: preview.append(args)
        )
    fine, native, target, mask = preview[0]
    assert native.shape == target.shape == mask.shape == (1, 2, 2, 10, 10)
    assert not native.requires_grad and native.dtype == torch.float32
    expected = (
        7 * torch.sigmoid(torch.tensor(-4.0)) + 0.5 * torch.sigmoid(torch.tensor(3.0))
    ) / 7.5
    torch.testing.assert_close(native[0, 0, 0, 0, 0], expected)
    assert fine.shape == logits.shape and native[:, 1].allclose(torch.full_like(native[:, 1], 0.5))
    pred = native[:, 0]
    bce = F.binary_cross_entropy(pred, torch.ones_like(pred))
    dice = (2 * pred.sum() + 1e-6) / (pred.sum() + pred.numel() + 1e-6)
    torch.testing.assert_close(stats.losses[0], (bce + 1 - dice) / 2)
    torch.testing.assert_close(stats.losses[1], torch.tensor(0.45))
    stats.losses.sum().backward()
    assert (logits.grad[..., :15, :15, :15] < 0).all()
    for axis in (-3, -2, -1):
        assert logits.grad.select(axis, -1).eq(0).all()  # incomplete native cells


def test_masks_and_supported_crop_counts_are_independent_per_head():
    raw = torch.ones(3, 1, 4, 4, 4)
    raw[:, :, 0] = 0
    valid = torch.ones_like(raw, dtype=torch.bool)
    valid[:, :, 1] = False
    targets = torch.ones(3, 2, 4, 4, 4)
    targets[0, 0, 2] = -1
    targets[1, 1] = -1
    targets[2] = -1
    logits = torch.zeros_like(targets, requires_grad=True)
    stats = segmentation_loss(logits, targets, FINE, target_validity(raw, valid))
    assert stats.counts.tolist() == [2, 1]
    metrics = stats.metrics("train")
    assert metrics["train/foreground_dice"] == 1
    assert metrics["train/medial_mae"] == 0.5
    stats.losses.sum().backward()
    assert logits.grad[:, :, :2].eq(0).all() and logits.grad[2].eq(0).all()
    assert logits.grad[1, 1].eq(0).all() and logits.grad[0, 0, 2].eq(0).all()
    assert logits.grad[0, 1, 2:].lt(0).all() and logits.grad[:2, 0, 3].lt(0).all()
    empty = segmentation_loss(logits, torch.full_like(targets, -1), FINE, valid)
    assert not empty.metrics("val") and empty.losses.eq(0).all()
    assert torch.autograd.grad(empty.losses.sum(), logits)[0].eq(0).all()


def test_paired_observation_never_blends_clean_data_or_labels_and_rotation_skips_heads():
    raw = torch.full((1, 1, 3, 6, 6), 0.3)
    raw[:, :, 1] = 0.9
    calls = []

    def model(state, t, pitch, *, return_segmentation=False):
        calls.append((state, t, return_segmentation))
        if return_segmentation:
            return state, torch.cat((state, -state), dim=1)
        return state

    def run():
        return flow_loss(
            model,
            raw,
            (8, 4, 4),
            (8, 4, 4),
            6,
            2,
            42,
            section_dropout=1,
            rotation_weight=0.01,
            return_segmentation=True,
        )

    losses, logits = run()
    assert losses[-1] == 1 and losses[1] > 0
    assert [c[2] for c in calls] == [False, True]
    assert all(t.eq(1).all() for _, t, _ in calls)
    raw[:, :, 1] = 0.1
    assert torch.equal(logits, run()[1])
    targets = torch.full_like(raw.expand(-1, 2, -1, -1, -1), -1)
    targets[:, :, 1] = 1  # the artificial input gap remains valid supervision
    stats = segmentation_loss(logits, targets, (8, 4, 4), target_validity(raw, None))
    assert (stats.losses > 0).all()


def test_validation_reuses_native_first_step_not_synthetic_or_rotated_prediction():
    calls = []
    raw = torch.rand(1, 1, 4, 8, 8) * 0.8 + 0.1

    def model(state, t, spacing, *, return_segmentation=False):
        calls.append((t, spacing, return_segmentation))
        if return_segmentation:
            return state, torch.cat((state, -state), dim=1)
        return state

    _, logits = evaluate_view(
        model,
        raw,
        (8, 4, 4),
        (8, 8, 4),
        None,
        steps=3,
        side=8,
        view=0,
        return_segmentation=True,
    )
    assert len(calls) == 9
    assert [c for c in calls if c[2]] == [(1.0, (8, 4, 4), True)]
    assert torch.equal(logits[:, 0], -logits[:, 1])


def test_mixed_rank_gradients_are_not_diluted_by_unlabeled_crops(cfg):
    module = VoxelDiT2CPTModule(**cfg["model"], segmentation=True)
    losses = torch.tensor([3.0, 1.0], requires_grad=True)
    local = SegmentationStats(
        losses, torch.tensor([1.0, 0.2]), torch.tensor([2.0, 1.0]), torch.zeros(2)
    )
    empty = SegmentationStats.unpaired(module.model.segmentation_heads)
    total = local.detached() + empty.detached()
    module.trainer = SimpleNamespace(
        world_size=2, strategy=SimpleNamespace(reduce=lambda x, reduce_op: total)
    )
    left, metrics = module._joint_loss(torch.tensor(0.1), local)
    right, other = module._joint_loss(torch.tensor(0.2), empty)
    assert metrics["train/medial_loss"] == other["train/medial_loss"] == 1
    assert metrics["train/foreground_loss"] == 1.5
    mean = (left + right) / 2
    assert mean.item() == pytest.approx(0.15 + 0.002 * 1.5 + 0.005)
    mean.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([0.001, 0.005]))
    assert all(
        p.grad is not None and not p.grad.any()
        for p in module.model.segmentation_heads.parameters()
    )


def test_joint_gradient_reaches_both_heads_and_shared_tokens(tiny_grids):
    model = VoxelDiT2(4, 16, 1, 2, segmentation=True)
    raw = torch.rand(2, 1, 8, 8, 8)
    _, logits = flow_loss(model, raw, FINE, (8, 4, 4), 8, 4, 13, return_segmentation=True)
    stats = segmentation_loss(logits, torch.ones_like(logits), FINE, target_validity(raw, None))
    stats.losses.sum().backward()
    for layer in (model.embed, *model.segmentation_heads.values()):
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0


def test_face_seams_charge_steps_at_patch_faces_but_not_ramps_or_inner_edges():
    ramp = (torch.arange(16.0) / 16).expand(2, 2, 16, 16, 16)
    assert face_seams(ramp, 4).shape == (2, 2) and not face_seams(ramp, 4).any()
    inner = torch.zeros(1, 1, 16, 16, 16)
    inner[..., 6:] = 1  # a real edge two voxels away from the faces at 4, 8 and 12
    assert not face_seams(inner, 4).any()
    blocks = torch.zeros(1, 1, 16, 16, 16)
    blocks[..., 8:] = 1  # the same edge exactly on a face
    # One of three faces along one of three axes steps by one.
    assert face_seams(blocks, 4).item() == pytest.approx(1 / 9)
    assert not face_seams(blocks[..., :4, :4, :4], 4).any()  # a single patch has no face


def test_each_head_weighs_its_own_seam_term_in_the_joint_loss(cfg):
    weights = {"foreground_seam_weight": 0.5, "medial_seam_weight": 0.25}
    module = VoxelDiT2CPTModule(**cfg["model"], segmentation=True, **weights)
    seams = torch.tensor([0.4, 0.2], requires_grad=True)
    local = SegmentationStats(torch.zeros(2), torch.zeros(2), torch.tensor([2.0, 1.0]), seams)
    module.trainer = SimpleNamespace(
        world_size=2, strategy=SimpleNamespace(reduce=lambda x, reduce_op: x)
    )
    loss, metrics = module._joint_loss(torch.tensor(0.1), local)
    # Two ranks, two labeled foreground crops and one medial crop: scales 1 and 2.
    assert loss.item() == pytest.approx(0.1 + 0.5 * 0.4 * 1 + 0.25 * 0.2 * 2)
    assert metrics["train/foreground_seam"].item() == pytest.approx(0.2)
    assert metrics["train/medial_seam"].item() == pytest.approx(0.2)
    loss.backward()
    torch.testing.assert_close(seams.grad, torch.tensor([0.5, 0.5]))


def test_head_warmup_keeps_segmentation_gradients_out_of_the_backbone(tiny_grids):
    model = VoxelDiT2(4, 16, 1, 2, segmentation=True)
    model.detach_heads = True
    raw = torch.rand(2, 1, 8, 8, 8)
    _, logits = flow_loss(model, raw, FINE, (8, 4, 4), 8, 4, 13, return_segmentation=True)
    stats = segmentation_loss(
        logits, torch.ones_like(logits), FINE, target_validity(raw, None), patch=4
    )
    (stats.losses.sum() + stats.seams.sum()).backward()
    assert model.embed.weight.grad is None
    for head in model.segmentation_heads.values():
        assert torch.isfinite(head.weight.grad).all() and head.weight.grad.abs().sum() > 0


def test_joint_checkpoints_saved_before_the_seam_and_warmup_options_still_resume(cfg):
    module = VoxelDiT2CPTModule(**cfg["model"], segmentation=True)
    new = ("foreground_seam_weight", "medial_seam_weight", "segmentation_warmup")
    old = {key: value for key, value in module.hparams.items() if key not in new}
    assert module.saved_hparams(old) == dict(module.hparams)
    plain = VoxelDiT2CPTModule(**cfg["model"])
    assert not set(new) & set(plain.hparams) and not set(new) & set(plain.saved_hparams({}))
    with pytest.raises(ValueError, match="warmup"):
        VoxelDiT2CPTModule(**cfg["model"], segmentation=True, segmentation_warmup=-1)


def test_checkpoints_saved_under_the_earlier_seam_names_still_resume(cfg):
    weights = {"foreground_seam_weight": 0.05, "medial_seam_weight": 0.05}
    module = VoxelDiT2CPTModule(**cfg["model"], segmentation=True, **weights)
    old = dict(module.hparams)
    old["seam_weight"] = old.pop("reconstruction_seam_weight")
    old["segmentation_seam_weight"] = old.pop("foreground_seam_weight")
    del old["medial_seam_weight"]
    assert module.saved_hparams(old) == dict(module.hparams)
    # One shared weight cannot stand for two different ones.
    split = VoxelDiT2CPTModule(**cfg["model"], segmentation=True, medial_seam_weight=0.2)
    assert module.saved_hparams(old) != dict(split.hparams)
    plain = VoxelDiT2CPTModule(**cfg["model"])
    saved = dict(plain.hparams)
    saved["seam_weight"] = saved.pop("reconstruction_seam_weight")
    assert plain.saved_hparams(saved) == dict(plain.hparams)
