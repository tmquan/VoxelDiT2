"""Voxel order, conditioning and joint training-path invariants."""

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.inference import reconstruct
from voxeldit2.iso4nm.losses import SegmentationStats, flow_loss
from voxeldit2.iso4nm.models.layers import Block, rotary_grid, rotate
from voxeldit2.iso4nm.modules import VoxelDiT2Module
from voxeldit2.iso4nm.transforms import FINE, measured, observation


def test_rotary_positions_distinguish_all_three_axes():
    with pytest.raises(ValueError, match="at least 8"):
        VoxelDiT2(4, 16, 1, 4)
    with pytest.raises(ValueError, match="at least 8"):
        rotary_grid(2, 4, "cpu")
    for width in (8, 80):
        positions = rotary_grid(2, width, "cpu")
        # The first three pairs encode X, Y, Z while tokens flatten in ZYX order.
        changed = positions[[1, 2, 4], :3] != positions[0, :3]
        assert torch.equal(changed, torch.eye(3, dtype=torch.bool))
    rotated = rotate(torch.arange(8.0), torch.full((4,), 1j))
    torch.testing.assert_close(rotated, torch.tensor([-1.0, 0, -3, 2, -5, 4, -7, 6]))


def test_cancelling_outliers_cannot_hide_native_error():
    spacing = (40, 4, 4)
    raw = torch.full((1, 1, 4, 40, 40), 0.75)
    outliers = torch.full((1, 1, 40, 40, 40), 0.75)
    outliers[:, :, 2] = -0.5
    outliers[:, :, 3] = 2.0

    def predictor(state, t, pitch):
        return outliers

    torch.testing.assert_close(measured(outliers, raw, spacing)[0], raw)
    _, mae, *_ = flow_loss(predictor, raw, spacing, spacing, 40, 4, 11)
    exported = reconstruct(predictor, torch.full_like(outliers, 0.75), spacing)
    projected, target = measured(exported, raw, spacing)
    torch.testing.assert_close(mae, (projected - target).abs().mean())
    assert mae > 0.01


def test_training_path_reproduces_the_native_straight_line():
    spacing, observed = (40, 4, 4), (40, 40, 4)
    raw = torch.arange(4).remainder(2).float().view(1, 1, 4, 1, 1).expand(4, 1, 4, 40, 40)
    x1 = observation(raw, spacing, observed, 40, torch.Generator().manual_seed(11))
    degraded, _ = measured(x1, raw, spacing)

    def oracle(state, t, pitch):
        assert pitch == observed and (t < 1).any()
        actual, target = measured(state, raw, spacing)
        torch.testing.assert_close(
            actual, torch.lerp(target, degraded, t[:, None, None, None, None])
        )
        return raw.repeat_interleave(10, dim=2)

    _, mae, *_ = flow_loss(oracle, raw, spacing, observed, 40, 4, 11)
    assert mae < 1e-6


def test_only_fine_tokens_feed_both_heads_in_foreground_medial_order(tiny_grids):
    model = VoxelDiT2(4, 16, 1, 2, patch_halo=1)
    x = torch.rand(1, 1, 16, 16, 16)
    calls = []

    def observe(name, value):
        def hook(layer, args, output):
            calls.append((name, args[0]))
            assert output.shape == (1, 4**3, 6**3)
            return torch.full_like(output, value)

        return hook

    model.segmentation_heads["foreground"].register_forward_hook(observe("foreground", 2))
    model.segmentation_heads["medial"].register_forward_hook(observe("medial", -3))
    plain = model(x, 1, FINE)
    assert not calls
    image, logits = model(x, 1, FINE, return_segmentation=True)
    assert torch.equal(image, plain)
    assert [name for name, _ in calls] == ["foreground", "medial"]
    assert calls[0][1] is calls[1][1]
    assert logits[:, 0].eq(2).all() and logits[:, 1].eq(-3).all()


@torch.no_grad()
def test_conditioning_keeps_samples_separate(tiny_grids):
    torch.manual_seed(2)
    model = VoxelDiT2(4, 16, 1, 2).eval()
    for layer in (model.geometry, model.mod, model.out):
        layer.weight.normal_(std=0.1)
    x = torch.rand(2, 1, 8, 8, 8)
    t = torch.tensor([0.2, 0.7])
    spacing = torch.tensor([[30, 6, 6], [40, 8, 8]])
    expected = torch.cat([model(x[i : i + 1], t[i], spacing[i]) for i in range(2)])
    torch.testing.assert_close(model(x, t, spacing), expected)
    torch.testing.assert_close(model(x, t[:, None], spacing), expected)
    torch.testing.assert_close(model(x, t[0], spacing[:1]), model(x, t[0].expand(2), spacing[0]))
    with pytest.raises(ValueError, match="spacing"):
        model(x, t, spacing.T)
    with pytest.raises(ValueError, match="time"):
        model(x[:1], t, FINE)
    with pytest.raises(ValueError, match="time"):
        model(x, t[None], FINE)


@torch.no_grad()
def test_patch_tokens_and_voxels_both_follow_zyx_order(tiny_grids):
    model = VoxelDiT2(4, 8, 1, 1, ar=False, patch_halo=0).eval()
    axis = torch.arange(8)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    patch = (z // 4) * 4 + (y // 4) * 2 + x // 4
    voxel = (z % 4) * 16 + (y % 4) * 4 + x % 4
    volume = (64 * patch + voxel).float()[None, None]
    sequence = torch.arange(512.0).view(1, 8, 64)
    embedded = []
    model.embed.register_forward_pre_hook(lambda _, args: embedded.append(args[0]))
    # Inject a known readout so a matching pair of wrong permutations cannot cancel out.
    model.out.register_forward_hook(lambda *_: 2 * sequence)
    result = model(volume, 1.0, FINE)
    torch.testing.assert_close(embedded[0], 2 * sequence - 1)
    torch.testing.assert_close(result, 2 * volume)


def test_lightning_checkpointing_replays_each_grid_and_preserves_joint_gradients(cfg):
    torch.manual_seed(42)
    cfg["model"]["depth"] = 4  # blocks on both sides of the context insertion
    module = VoxelDiT2Module(**cfg["model"])
    plain = VoxelDiT2Module(**cfg["model"], checkpointing=False)
    # Exercise attention and MLP gradients past the zero-initialized residual gates.
    with torch.no_grad():
        for block in module.model.patch_blocks:
            block.adaLN_modulation[-1].weight.normal_(std=0.05)
    calls = []
    module.model.patch_blocks[0].register_forward_pre_hook(
        lambda _, args: calls.append(args[0].shape[:2])
    )
    module.configure_model()
    module.configure_model()
    plain.configure_model()
    assert all(isinstance(b, CheckpointWrapper) for b in module.model.patch_blocks)
    assert all(isinstance(b, Block) for b in plain.model.patch_blocks)
    plain.load_state_dict(module.state_dict(), strict=True)
    x = torch.rand(2, 1, 16, 16, 16)

    def run(model):
        image, logits = model(x, 1, FINE, return_segmentation=True)
        (image.mean() + logits.square().mean()).backward()
        return image.detach(), logits.detach(), [p.grad for p in model.parameters()]

    with torch.inference_mode():
        module.eval()(x[:1], 1, FINE)
    checkpointed = run(module.train())
    assert calls == [(1, 1), (1, 8), (1, 64), (2, 1), (2, 8), (2, 64), (2, 64), (2, 8), (2, 1)]
    assert all(g is not None for g in checkpointed[2])
    assert module.model.patch_blocks[0].attn.qkv.weight.grad.abs().sum() > 0
    torch.testing.assert_close(run(plain), checkpointed)


def test_cuda_fit_keeps_checkpoint_replay_outside_compile(cfg, monkeypatch):
    module = VoxelDiT2Module(**cfg["model"])
    module.configure_model()
    compiled = []
    monkeypatch.setattr(VoxelDiT2Module, "device", torch.device("cuda"))
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: compiled.append(fn) or fn)
    module.on_fit_start()
    assert compiled == [module.model.fine_readout]


@pytest.mark.parametrize(
    "ar,side,expected", [(False, 16, [64]), (True, 16, [1, 8, 64]), (True, 24, [8, 27, 216])]
)
def test_shared_transformer_fits_a_small_isotropic_pair(ar, side, expected, tiny_grids):
    torch.manual_seed(1)
    model = VoxelDiT2(4, 32, 2, 4, ar=ar, checkpointing=True)
    raw = torch.arange(side).remainder(2).float().expand(2, 1, side, side, side)
    lengths = []
    hook = model.embed.register_forward_hook(lambda _, args, out: lengths.append(out.size(1)))
    torch.testing.assert_close(model(raw, 1.0, FINE), raw)
    hook.remove()
    assert lengths == expected
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        loss, *_ = flow_loss(model, raw, FINE, (8, 8, 8), side, 4, 21)
        loss = loss + SegmentationStats.unpaired(model.segmentation_heads).losses.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.75
    assert all(p.grad is not None for p in model.parameters())
