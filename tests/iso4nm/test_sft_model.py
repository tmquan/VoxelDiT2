"""Fine-grid output order and strict CPT-to-SFT weight transfer."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import yaml
from einops import rearrange

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.models import load_cpt, predict_clean
from voxeldit2.iso4nm.modules import VoxelDiT2CPTModule
from voxeldit2.iso4nm.transforms import FINE
from voxeldit2.train import main


@pytest.mark.parametrize("side", [240, 480])
def test_standalone_sft_config_and_joint_shape(monkeypatch, side):
    check = Mock()
    monkeypatch.setattr("voxeldit2.train.check_inputs", check)
    with pytest.raises(SystemExit) as exit_info:
        main(["fit", "-c", "configs/iso4nm_sft.yaml", "--check", f"--model.crop={side}"])
    assert exit_info.value.code == 0
    module, data = check.call_args.args
    assert module.hparams.init == "outputs/cpt_lightning/best.ckpt"
    assert len(data.hparams.label_pairs) == 17 and data.hparams.batch_size == 2
    assert module.hparams.lr == 1e-5 and module.hparams.warmup == 500
    assert module.hparams.segmentation
    declared = yaml.safe_load(Path("configs/iso4nm_sft.yaml").read_text())["model"]
    weights = ("mse_weight", "mae_weight", "reconstruction_seam_weight", "rotation_weight")
    seams = ("foreground_seam_weight", "medial_seam_weight", "segmentation_warmup")
    for key in (*weights, "foreground_weight", "medial_weight", *seams):
        assert module.hparams[key] == declared[key]
    with torch.device("meta"):
        x = torch.empty(2, 1, side, side, side)
        image, logits = module(x, 1, FINE, return_segmentation=True)
        assert image.shape == x.shape and logits.shape == (2, 2, side, side, side)


def test_heads_run_only_at_finest_scale_in_foreground_medial_order(tiny_grids):
    model = VoxelDiT2(4, 16, 1, 2, ar=True, segmentation=True)
    x = torch.rand(1, 1, 16, 16, 16)
    calls = []
    values = torch.arange(16**3, dtype=x.dtype).reshape(1, 64, 64)

    def readout(name, sign):
        def hook(layer, args, output):
            calls.append((name, args[0]))
            return sign * values

        return hook

    model.segmentation_heads["foreground"].register_forward_hook(readout("foreground", 1))
    model.segmentation_heads["medial"].register_forward_hook(readout("medial", -1))
    plain = model(x, 1, FINE)
    assert not calls
    image, logits = predict_clean(model, x, 1, FINE, return_segmentation=True)
    assert torch.equal(image, plain)
    assert [name for name, _ in calls] == ["foreground", "medial"]
    assert calls[0][1] is calls[1][1]
    expected = rearrange(values, "b (z y x) (d h w) -> b (z d) (y h) (x w)", z=4, y=4, d=4, h=4)
    assert torch.equal(logits[:, 0], expected) and torch.equal(logits[:, 1], -expected)
    with pytest.raises(ValueError, match="segmentation heads"):
        VoxelDiT2(4, 16, 1, 2)(x, 1, FINE, return_segmentation=True)


@pytest.fixture
def cpt_path(cfg, fit):
    fit()
    return Path(cfg["trainer"]["default_root_dir"]) / "best.ckpt"


def test_warm_start_preserves_reconstruction_and_only_initializes_new_heads(cfg, cpt_path):
    source = VoxelDiT2CPTModule.load_from_checkpoint(
        cpt_path, map_location="cpu", weights_only=True
    )
    module = VoxelDiT2CPTModule(**{**cfg["model"], "segmentation": True, "init": str(cpt_path)})
    initial = {k: v.clone() for k, v in module.model.segmentation_heads.state_dict().items()}
    module.initialize_weights()
    assert module.schedule_steps is None
    assert "segmentation" not in source.hparams
    for k, v in source.state_dict().items():
        assert torch.equal(module.state_dict()[k], v)
    for k, v in initial.items():
        assert torch.equal(module.model.segmentation_heads.state_dict()[k], v)
    x = torch.rand(2, 1, 16, 16, 16)
    assert torch.equal(source(x, 1, FINE), module(x, 1, FINE, return_segmentation=True)[0])


@pytest.mark.parametrize("fault", ["missing", "shape", "extra", "ar", "nonfinite", "sft"])
def test_cpt_initializer_rejects_incompatible_weights(cfg, cpt_path, fault):
    ckpt = torch.load(cpt_path, weights_only=True)
    weights = ckpt["state_dict"]
    if fault == "missing":
        del weights["model.out.weight"]
    elif fault == "shape":
        weights["model.embed.weight"] = weights["model.embed.weight"][:1]
    elif fault == "extra":
        weights["model.extra"] = torch.ones(1)
    elif fault == "ar":
        ckpt["hyper_parameters"]["ar"] = False
    elif fault == "nonfinite":
        weights["model.out.bias"][0] = torch.inf
    else:
        ckpt["hyper_parameters"]["segmentation"] = True
    torch.save(ckpt, cpt_path)
    model = VoxelDiT2CPTModule(**cfg["model"], segmentation=True)
    with pytest.raises(ValueError, match="CPT"):
        load_cpt(model.model, cpt_path)
