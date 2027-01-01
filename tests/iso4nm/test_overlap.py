"""Symmetric patch geometry, scratch configuration and checkpoint compatibility."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import yaml

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm import DEFAULT_ROOT
from voxeldit2.iso4nm.models.network import _assemble, _windows
from voxeldit2.iso4nm.modules import VoxelDiT2Module
from voxeldit2.iso4nm.transforms import FINE
from voxeldit2.train import main


@pytest.mark.parametrize("side", [240, 480])
def test_joint_scratch_profile_is_self_contained(side, monkeypatch):
    config = "configs/iso4nm_joint_scratch.yaml"
    scratch = yaml.safe_load(Path(config).read_text())
    assert scratch["trainer"]["default_root_dir"] == DEFAULT_ROOT == "outputs/joint_scratch"
    assert not scratch.get("ckpt_path")
    check = Mock()
    monkeypatch.setattr("voxeldit2.train.check_inputs", check)
    with pytest.raises(SystemExit) as exit_info:
        main(["fit", "-c", config, "--check", f"--model.crop={side}"])
    assert exit_info.value.code == 0
    module, data = check.call_args.args
    with torch.device("meta"):
        defaults = VoxelDiT2Module()
    assert dict(defaults.hparams) == {**scratch["model"], "seed": scratch["seed_everything"]}
    assert dict(module.hparams) == {**defaults.hparams, "crop": side}
    assert module.hparams.lr == 1e-5 and module.hparams.warmup == 500
    assert len(data.hparams.label_pairs) == 17 and data.hparams.batch_size == 2
    assert data.hparams.crop == side
    model = module.model
    assert model.patch == 16 and model.patch_halo == 2 and model.refiner is not None
    assert model.embed.in_features == 8000
    assert all(
        head.out_features == 8000 for head in (model.out, *model.segmentation_heads.values())
    )
    lengths = []
    model.embed.register_forward_hook(lambda _, args, out: lengths.append(out.size(1)))
    with torch.device("meta"):
        x = torch.empty(2, 1, side, side, side)
        image, logits = module(x, 1, FINE, return_segmentation=True)
        assert image.shape == x.shape and logits.shape == (2, 2, side, side, side)
    assert lengths == [((side // factor + 15) // 16) ** 3 for factor in (4, 2, 1)]


@pytest.mark.parametrize("side,halo", [(3, 1), (6, 1), (8, 2), (12, 0)])
def test_window_roundtrip_including_partial_coarse_patches(side, halo):
    x = torch.randn(2, 1, side, side, side, requires_grad=True)
    windows = _windows(x, 4, halo)
    y = _assemble(windows, (side + 3) // 4, 4 + 2 * halo, halo, side)
    torch.testing.assert_close(y, x, rtol=0, atol=0)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_window_coordinates_and_normalized_face_edge_and_corner_gradients():
    x = torch.arange(32**3).reshape(1, 1, 32, 32, 32).float()
    windows = _windows(x, 16, 2).view(8, 20, 20, 20)
    assert windows[0, 0, 0, 0] == 0 and windows[-1, -1, -1, -1] == x.max()
    assert windows[5, 0, 3, 2] == x[0, 0, 14, 1, 16]  # ZYX token (1, 0, 1)
    blocks = torch.ones(1, 8, 8000, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = _assemble(blocks.bfloat16(), 2, 20, 2, 32)
    assert y.dtype == torch.float32 and y.eq(1).all()
    for location, count in [((0, 0, 0), 1), ((8, 8, 15), 2), ((8, 16, 15), 4), ((16, 15, 16), 8)]:
        (grad,) = torch.autograd.grad(y[(0, 0, *location)], blocks, retain_graph=True)
        assert (grad > 0).sum() == count
        assert grad.sum().item() == pytest.approx(1, abs=0.004)
    # A constant step between tokens becomes a monotone taper, not a shifted hard cut.
    step = torch.arange(8).remainder(2).float().view(1, 8, 1).expand_as(blocks)
    line = _assemble(step, 2, 20, 2, 32)[0, 0, 8, 8]
    assert line[:14].eq(0).all() and line[18:].eq(1).all()
    assert line[13:19].diff().gt(0).all()


def test_shared_fine_refiner_does_not_mix_heads_or_change_coarse_passes(tiny_grids):
    model = VoxelDiT2(4, 16, 1, 2, patch_halo=1)
    x = torch.rand(1, 1, 24, 24, 24)
    assert model.refiner.eq(0).all()
    torch.testing.assert_close(model(x, 1, FINE), x)
    with torch.no_grad():
        model.out.bias.fill_(0.2)
        model.refiner[0, 0, 1, 1, 2] = 1
        for i, head in enumerate(model.segmentation_heads.values(), 1):
            head.weight.zero_()
            head.bias.fill_(i)
    plain = model(x, 1, FINE)
    image, logits = model(x, 1, FINE, return_segmentation=True)
    torch.testing.assert_close(image, plain, atol=0, rtol=0)
    torch.testing.assert_close(image, x + 0.4)  # +0.1 twice, then +0.2 at the finest scale
    assert logits[:, 0].eq(2).all() and logits[:, 1].eq(4).all()
    logits.sum().backward()
    assert model.refiner.grad.abs().sum() > 0
    assert all(h.bias.grad.abs().sum() > 0 for h in model.segmentation_heads.values())


def test_compiled_fine_readout_matches_convolution_and_both_gradients():
    torch.manual_seed(42)
    model = VoxelDiT2(4, 16, 1, 2, patch_halo=1, spatial_refinement=True)
    with torch.no_grad():
        model.refiner.normal_(std=0.1)
    blocks = torch.randn(2, 8, 6**3, requires_grad=True)
    eager = model.fine_readout(blocks, 2, 8)
    compiled = torch.compile(model.fine_readout, backend="eager", fullgraph=True)
    result = compiled(blocks, 2, 8)
    torch.testing.assert_close(result, eager)
    upstream = torch.randn_like(eager)
    params = (blocks, model.refiner)
    torch.testing.assert_close(
        torch.autograd.grad(result, params, upstream),
        torch.autograd.grad(eager, params, upstream),
        rtol=1e-5,
        atol=2e-5,
    )


def test_resume_rejects_changed_geometry_and_probe_settings(cfg):
    opts = cfg["model"]
    module = VoxelDiT2Module(**opts)
    checkpoint = {"hyper_parameters": dict(module.hparams), "schedule_steps": 5}
    changes = dict(
        patch_halo=0,
        spatial_refinement=False,
        shift_every=3,
        reconstruction_shift_weight=0.0,
        foreground_shift_weight=0.0,
        medial_shift_weight=0.0,
    )
    module.on_load_checkpoint(checkpoint)
    for key, value in changes.items():
        changed = VoxelDiT2Module(**{**opts, key: value})
        with pytest.raises(ValueError, match="Resume config changed: " + key):
            changed.on_load_checkpoint(checkpoint)
