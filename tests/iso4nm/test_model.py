"""Voxel order, conditioning, EMA import and training-path invariants."""

import pytest
import torch

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.inference import reconstruct
from voxeldit2.iso4nm.losses import flow_loss
from voxeldit2.iso4nm.models import load_pixeldit2
from voxeldit2.iso4nm.models.layers import rotary_grid, rotate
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


def test_local_ema_import(tmp_path):
    model = VoxelDiT2(2, 80, 1, 1)
    path = tmp_path / "local.ckpt"
    with pytest.raises(FileNotFoundError, match="--model.init=null"):
        load_pixeldit2(model, path)
    kernel = torch.randn(80, 12)
    src = {
        "s_embedder.proj.weight": kernel,
        "s_embedder.proj.bias": model.embed.bias,
        "in_context_posemb": model.context,
        "y_embedder.embedding_table.weight": torch.randn(2, 80),
        "final_layer.norm.weight": model.norm.weight,
        "final_layer.adaLN_modulation.1.weight": model.mod.weight,
        "final_layer.adaLN_modulation.1.bias": model.mod.bias,
        "final_layer.linear.weight": torch.randn(12, 80),
        "final_layer.linear.bias": torch.randn(12),
    }
    for k, v in model.state_dict().items():
        if k.startswith(("patch_blocks.", "time.")):
            src[k.replace("time.", "t_embedder.mlp.")] = v
    torch.save({"state_dict": {f"ema_denoiser.{k}": v for k, v in src.items()}}, path)
    load_pixeldit2(model, path)
    plane = torch.rand(4)
    torch.testing.assert_close(model.embed.weight @ plane.repeat(2), kernel @ plane.repeat(3))
    for part in ("weight", "bias"):
        rgb = src[f"final_layer.linear.{part}"]
        grey = torch.stack([pixel.mean(0) for pixel in rgb.split(3)])
        torch.testing.assert_close(getattr(model.out, part), torch.cat((grey, grey)) * 0.01)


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
    model = VoxelDiT2(4, 8, 1, 1).eval()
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
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.75
    assert all(p.grad is not None for p in model.parameters())
