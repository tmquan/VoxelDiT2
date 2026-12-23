import fcntl
import os
import sys
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import RichProgressBar
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.callbacks import capture_panel, log_validation
from voxeldit2.iso4nm.datasets import Crops
from voxeldit2.iso4nm.inference import reconstruct
from voxeldit2.iso4nm.losses import flow_loss
from voxeldit2.iso4nm.models import load_pixeldit2
from voxeldit2.iso4nm.models.layers import rotary_grid, rotate
from voxeldit2.iso4nm.modules import cpt, train
from voxeldit2.iso4nm.transforms import (
    FINE,
    match_measurements,
    measured,
    native_shape,
    observation,
)
from voxeldit2.train import check_inputs, load_config


@pytest.mark.parametrize(
    "override",
    [
        "init",
        "init=",
        "init=~",
        "init=#weights.ckpt",
        "init= #local weights",
        "init=~ #local weights",
        "init=false",
        "init=''",
        "steps=true",
        "num_sanity_val_steps=-1",
        "num_sanity_val_steps=1.5",
        "num_sanity_val_steps=true",
        "val_diffusion_steps=0",
        "val_diffusion_steps=1.5",
        "val_diffusion_steps=true",
        "rotation_every=0",
        "rotation_every=true",
        "rotation_weight=-0.1",
        "rotation_weight=.inf",
        "section_dropout=true",
        "section_dropout=1.1",
        "section_dropout=.nan",
        "lr=.nan",
        "lr=.inf",
        "workers=0.5",
        "batch_size=0",
        "model.ar=1",
        "model.depth=-1",
    ],
)
def test_invalid_training_override_is_rejected(override):
    with pytest.raises(ValueError):
        load_config("configs/iso4nm_cpt.yaml", [override])


def test_rotary_positions_distinguish_all_three_axes():
    with pytest.raises(ValueError, match="at least 8"):
        load_config("configs/iso4nm_cpt.yaml", ["init=null", "model.width=16", "model.heads=4"])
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
    with pytest.raises(FileNotFoundError, match="init=null"):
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


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize(
    "overrides,side,token_counts",
    [([], 480, [8**3, 15**3, 30**3]), (["crop=240"], 240, [4**3, 8**3, 15**3])],
)
def test_isotropic_grids_and_patch_counts(overrides, side, token_counts, batch_size):
    cfg = load_config("configs/iso4nm_cpt.yaml", [*overrides, f"batch_size={batch_size}"])
    assert cfg["crop"] == side and cfg["batch_size"] == batch_size
    assert cfg["num_sanity_val_steps"] == 2
    assert cfg["eval_every"] == 500 and cfg["val_diffusion_steps"] == 1
    for spacing, shape in (
        ((30, 6, 6), (side * 2 // 15, side * 2 // 3, side * 2 // 3)),
        ((40, 4, 4), (side // 10, side, side)),
        ((40, 8, 8), (side // 10, side // 2, side // 2)),
    ):
        assert native_shape(side, spacing) == native_shape(side, spacing, cover=False) == shape
    # Exercise full H/16 shapes without allocating the volumes in CI.
    with torch.device("meta"):
        model = VoxelDiT2(**cfg["model"]).eval()
        lengths = []
        model.embed.register_forward_hook(lambda _, args, out: lengths.append(out.size(1)))
        x = torch.empty(cfg["batch_size"], 1, *([cfg["crop"]] * 3))
        assert model(x, 1.0, (30, 6, 6)).shape == x.shape
        assert lengths == token_counts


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


@pytest.fixture
def cfg(tmp_path, tiny_grids):
    folder = tmp_path / "EM"
    folder.mkdir()
    rng = np.random.default_rng(42)
    for name in ("train", "val"):
        with h5py.File(folder / f"{name}.h5", "w") as f:
            f["main"] = rng.integers(0, 256, (24, 24, 24), dtype=np.uint8)
    cfg = load_config(
        "configs/iso4nm_cpt.yaml",
        [
            "crop=16",
            "model.patch=4",
            "model.width=32",
            "model.heads=4",
            "model.depth=1",
            "init=null",
            "steps=1",
            "val_diffusion_steps=1",
            "workers=0",
            "batch_size=1",
        ],
    )
    cfg.update(data_root=str(tmp_path), output=str(tmp_path / "run"))
    cfg["datasets"] = {"EM": {"train": ["*.h5"], "val": ["val.h5"], "spacing": list(FINE)}}
    return cfg


@pytest.mark.parametrize("split", ["train", "val"])
def test_check_rejects_blank_inputs_before_a_run(cfg, tmp_path, split):
    with h5py.File(tmp_path / "EM" / f"{split}.h5", "r+") as f:
        f["main"][:] = 0
    with pytest.raises(ValueError, match="nonblank tissue"):
        check_inputs(cfg)
    assert not (tmp_path / "run").exists()


def test_preflight_and_validation_use_identical_fixed_views(cfg, monkeypatch):
    visited = []
    original = Crops.__getitem__

    def record(self, index):
        if not self.training:
            visited.append(index)
        return original(self, index)

    monkeypatch.setattr(Crops, "__getitem__", record)
    check_inputs(cfg)
    assert visited == list(range(8))
    visited.clear()
    train(cfg, torch.device("cpu"), 0, 1, False)
    assert visited == [0, *range(8)]  # one sanity view, then all fixed validation views


def test_sanity_checks_two_groups_before_training_and_resume(cfg, tmp_path, monkeypatch):
    for name in ("EM2", "EM3"):
        (tmp_path / name).symlink_to(tmp_path / "EM", target_is_directory=True)
        cfg["datasets"][name] = cfg["datasets"]["EM"]
    visits = []
    get_item = Crops.__getitem__

    def record(self, index):
        visits.append(("train" if self.training else "val", index))
        return get_item(self, index)

    monkeypatch.setattr(Crops, "__getitem__", record)
    for step in (1, 2):
        visits.clear()
        train({**cfg, "steps": step}, torch.device("cpu"), 0, 1, step > 1)
        assert visits[:3] == [("val", 0), ("val", 1), ("train", step - 1)]
        assert len(visits[3:]) == 24
    events = EventAccumulator(cfg["output"]).Reload()
    assert [e.step for e in events.Scalars("val/EM/model/mae")] == [1, 2]
    means = events.Scalars("val/mean_corrected_mae")
    assert [e.step for e in means] == [1, 2]
    for i, event in enumerate(means):
        scores = [events.Scalars(f"val/{name}/corrected/mae")[i].value for name in cfg["datasets"]]
        assert event.value == pytest.approx(np.mean(scores))


def test_failed_sanity_check_stops_before_training_or_writes(cfg, tmp_path, monkeypatch):
    def invalid_prediction(model, state, t, spacing):
        return torch.full_like(state, float("nan"))

    monkeypatch.setattr("voxeldit2.iso4nm.inference.predict.predict_clean", invalid_prediction)
    monkeypatch.setattr(
        cpt, "flow_loss", lambda *_: pytest.fail("Training started before validation")
    )
    with pytest.raises(FloatingPointError, match="Non-finite validation metrics"):
        train(cfg, torch.device("cpu"), 0, 1, False)
    assert not any((tmp_path / "run").iterdir())


def test_tensorboard_panel_preserves_rows_and_slice_orientation():
    writer = Mock()
    raw = torch.arange(64.0).view(4, 4, 4)
    x1 = raw[None, None] / 255
    panel = capture_panel(x1 + 150 / 255, FINE, (8, 4, 4), x1, x1 + 100 / 255, steps=35)
    expected = torch.cat((raw[2], raw[:, 2], raw[:, :, 2]), dim=1).byte()
    for (_, _, strip), offset in zip(panel, (0, 100, 150), strict=True):
        assert torch.equal(strip, expected + offset)
    log_validation(writer, 5, "EM", {}, panel)
    tag, image, step = writer.add_image.call_args.args
    assert tag == "val/EM/input_above_prediction" and step == 5
    assert image.dtype == np.uint8 and image.shape[-1] == 3
    assert np.ptp(image[:, : image.shape[1] // 4]) > 0
    legend = writer.add_text.call_args.args[1]
    for label in (
        "XY",
        "XZ",
        "YZ",
        "Degraded input",
        "Denoised output",
        "Corrected",
        "35 Euler steps",
        "Measured EM",
    ):
        assert label in legend


def test_train_panel_keeps_only_first_crop_slices_and_respects_native_pitch():
    raw = torch.arange(27.0).view(1, 1, 3, 3, 3) / 255
    x1 = torch.ones(2, 1, 4, 4, 4)
    x1[0].zero_()
    pred = torch.full_like(x1, 0.75, requires_grad=True)
    panel = capture_panel(
        raw, (6, 6, 6), (6, 12, 6), x1, pred, state=x1 + 0.5, t=torch.tensor([0.25, 1.0])
    )
    assert [label for label, _, _ in panel] == [
        "Noisy observation",
        "Model input",
        "Denoised output",
        "Measured EM",
    ]
    assert "0.250" in panel[1][1] and "one pass" in panel[2][1]
    for (_, _, strip), value in zip(panel[:3], (0, 128, 191), strict=True):
        assert strip.device.type == "cpu" and strip.dtype == torch.uint8
        assert strip.shape == (4, 12) and strip.eq(value).all()
    # 4 nm centres at 2, 6, 10, 14 nm fall in native cells 0, 1, 1, 2.
    index = torch.tensor([0, 1, 1, 2])
    xy = raw[0, 0, 1][index][:, index]
    assert torch.equal(panel[3][2][:, :4], (xy * 255).round().byte())


def test_train_images_reuse_main_pass_and_rotation_only_probes_one_crop(cfg, monkeypatch):
    cfg.update(steps=5, eval_every=3, batch_size=4)
    get_item, forward = Crops.__getitem__, VoxelDiT2.forward
    calls = []

    def named_crop(self, index):
        name, *crop = get_item(self, index)
        return ("ABABB"[index] if self.training else name), *crop

    def count_forward(self, *args):
        calls.append((self.training, torch.is_grad_enabled(), len(args[0])))
        return forward(self, *args)

    monkeypatch.setattr(Crops, "__getitem__", named_crop)
    monkeypatch.setattr(VoxelDiT2, "forward", count_forward)
    train(cfg, torch.device("cpu"), 0, 1, False)
    assert calls.count((True, True, 4)) == 5
    assert calls.count((True, False, 1)) == 1  # one probe, step 4
    assert calls.count((False, False, 1)) == 3 * (1 + 8 * 2)
    events = EventAccumulator(cfg["output"]).Reload()
    assert [e.step for e in events.Scalars("train/rotation_mae")] == [5]
    assert [e.step for e in events.Images("train/A/input_above_prediction")] == [3]
    assert [e.step for e in events.Images("train/B/input_above_prediction")] == [3, 5]
    assert [e.step for e in events.Images("val/EM/input_above_prediction")] == [3, 5]
    legends = events.Tensors("train/B/legend/text_summary")
    for event, source in zip(legends, (2, 4), strict=True):
        text = event.tensor_proto.string_val[0].decode()
        assert f"sample step {source}" in text and "Model input" in text and "one pass" in text


def test_lightning_rich_bar_keeps_redirected_stdout_plain(cfg, monkeypatch, capsys):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "180")
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    # Render even the single validation batch before Lightning hides its row.
    refresh = RichProgressBar.refresh
    monkeypatch.setattr(
        RichProgressBar, "refresh", lambda self, hard=False: refresh(self, hard=True)
    )
    train(cfg, torch.device("cpu"), 0, 1, False)
    log, display = capsys.readouterr()
    assert display.index("Sanity Checking") < display.index("Epoch")
    assert log.index("Sanity check: EM") < log.index("step=1/1")
    assert "Epoch" in display and "Validation" in display
    assert "loss:" in display and "native_mae:" in display and "lr:" in display
    assert "step=1/1" in log and "Saved " in log
    assert "\x1b" not in log and "Epoch" not in log


def test_resume_mid_epoch_keeps_absolute_crops_validation_and_saves(cfg, monkeypatch, capsys):
    indices = []
    get_item = Crops.__getitem__

    def record(self, index):
        if self.training:
            indices.append(index)
        return get_item(self, index)

    monkeypatch.setattr(Crops, "__getitem__", record)
    cfg.update(eval_every=2, save_every=3)
    train(cfg, torch.device("cpu"), 0, 1, False)
    train({**cfg, "steps": 5}, torch.device("cpu"), 0, 1, True)
    assert indices == list(range(5))
    events = EventAccumulator(cfg["output"]).Reload()
    assert [e.step for e in events.Scalars("val/EM/native_input/mae")] == [1, 2, 4, 5]
    assert [e.step for e in events.Images("train/EM/input_above_prediction")] == [1, 2, 4, 5]
    log, display = capsys.readouterr()
    assert [line.split()[-1] for line in log.splitlines() if line.startswith("Saved ")] == [
        "1",
        "3",
        "5",
    ]
    assert "\x1b" not in log and "Epoch" not in display


@pytest.mark.parametrize("steps", [35, 3])
def test_validation_runs_full_trajectory_for_both_inputs_and_logs_final_volume(
    cfg, monkeypatch, steps
):
    times, panels, corrected = [], [], []

    def probe(model, state, t, spacing):
        times.append(t)
        return torch.full_like(state, t)

    def project(pred, samples, pitch, *, valid):
        assert pred.eq(1 / steps).all()
        corrected.append(match_measurements(pred, samples, pitch, valid=valid))
        return corrected[-1]

    monkeypatch.setattr("voxeldit2.iso4nm.inference.predict.predict_clean", probe)
    monkeypatch.setattr(cpt, "match_measurements", project)
    monkeypatch.setattr(cpt, "log_validation", lambda *args: panels.append(args[-1]))
    train({**cfg, "val_diffusion_steps": steps}, torch.device("cpu"), 0, 1, False)
    # One sanity and eight fixed views with degraded, native and rotated native inputs.
    assert times == [i / steps for i in range(steps, 0, -1)] * 27
    assert len(corrected) == 18 and len(panels) == 1
    label, detail, output = panels[0][1]
    assert label == "Denoised output" and f"{steps} Euler steps" in detail
    assert "Corrected" in detail
    assert torch.equal(output[:, :16], (corrected[2][0, 0, 8] * 255).round().byte())


def test_validation_cannot_correct_with_hidden_detail_or_interpolated_means(cfg, monkeypatch):
    # Both targets have identical 8 nm averages, but different within-cell detail.
    base = torch.tensor([0.375, 0.375, 0.625, 0.625]).repeat(4).expand(1, 1, 16, 16, 16)
    detail = torch.tensor([-0.125, 0.125]).repeat(8)
    original, score = Crops.__getitem__, cpt.reconstruction_metrics
    errors = []

    def paired_crops(self, index):
        if self.training:
            return original(self, index)
        return "EM", base + (index % 2) * detail, FINE, (4, 4, 8), None

    def compare(candidates, raw, spacing, valid):
        assert not torch.equal(candidates["trilinear"], base)
        torch.testing.assert_close(candidates["corrected"], base)
        result = score(candidates, raw, spacing, valid)
        errors.append(result["corrected/mae"].item())
        return result

    monkeypatch.setattr(Crops, "__getitem__", paired_crops)
    monkeypatch.setattr(cpt, "reconstruct", lambda model, x, pitch, steps: torch.full_like(x, 0.25))
    monkeypatch.setattr(cpt, "reconstruction_metrics", compare)
    train({**cfg, "num_sanity_val_steps": 0}, torch.device("cpu"), 0, 1, False)
    assert errors == [0, 0.125] * 4
    events = EventAccumulator(cfg["output"]).Reload()
    assert events.Scalars("val/EM/native_input/corrected_mae")[0].value == 0
    assert events.Scalars("val/EM/native_input/rotation_mae")[0].value == 0
    assert events.Scalars("val/mean_corrected_mae")[0].value == 0.0625


def test_best_uses_corrected_validation_between_regular_saves_and_survives_resume(
    cfg, tmp_path, monkeypatch
):
    cfg.update(steps=3, eval_every=1, save_every=1000)
    # Sanity has the lowest error, but is not an eligible snapshot.
    scores = iter([0] + [0.3] * 8 + [0.1] * 8 + [0.2] * 8 + [0] + [0.4] * 8)
    original = cpt.reconstruction_metrics

    def score(*args):
        metrics = original(*args)
        mae = next(scores)
        metrics["corrected/mae"].fill_(mae)
        metrics["model/mae"].fill_(1 - mae)
        return metrics

    monkeypatch.setattr(cpt, "reconstruction_metrics", score)
    run = tmp_path / "run"
    for end in (3, 4):
        train({**cfg, "steps": end}, torch.device("cpu"), 0, 1, end == 4)
        best = torch.load(run / "best.pt", weights_only=True)
        assert best["step"] == 2 and best["mean_corrected_mae"] == pytest.approx(0.1)
        assert "optimizer" not in best
        VoxelDiT2(**best["config"]["model"]).load_state_dict(best["model"])
        assert torch.load(run / "last.pt", weights_only=True)["step"] == end


@pytest.mark.parametrize("fault", ["score", "manifest"])
def test_resume_refuses_invalid_best_before_writing(cfg, tmp_path, fault):
    device = torch.device("cpu")
    train(cfg, device, 0, 1, False)
    run = tmp_path / "run"
    best = torch.load(run / "best.pt", weights_only=True)
    if fault == "score":
        best["mean_corrected_mae"] = float("nan")
    else:
        best["manifest"]["val"].clear()
    torch.save(best, run / "best.pt")
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with pytest.raises(ValueError, match="validation"):
        train({**cfg, "steps": 2}, device, 0, 1, True)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


def test_resume_preserves_old_best_and_starts_masked_ranking(cfg, tmp_path):
    device = torch.device("cpu")
    train(cfg, device, 0, 1, False)
    run = tmp_path / "run"
    for name in ("last.pt", "best.pt"):
        state = torch.load(run / name, weights_only=True)
        for key in ("section_dropout", "rotation_every", "rotation_weight"):
            del state["config"][key]
        if name == "best.pt":
            del state["masked_validation"]
            state["mean_corrected_mae"] = 0.0  # impossible to beat under the old ranking
        torch.save(state, run / name)
    previous = (run / "best.pt").read_bytes()
    train({**cfg, "steps": 2}, device, 0, 1, True)
    assert (run / "best_unmasked.pt").read_bytes() == previous
    best = torch.load(run / "best.pt", weights_only=True)
    assert best["masked_validation"] and best["step"] == 2
    assert torch.load(run / "last.pt", weights_only=True)["step"] == 2
    with pytest.raises(ValueError, match="section_dropout"):
        train({**cfg, "section_dropout": 0.0, "steps": 3}, device, 0, 1, True)


@pytest.mark.parametrize("fault", ["weights", "moments", "metrics"])
def test_failed_update_never_replaces_a_good_checkpoint(cfg, tmp_path, monkeypatch, fault):
    device = torch.device("cpu")
    train(cfg, device, 0, 1, False)
    last = tmp_path / "run" / "last.pt"
    best = tmp_path / "run" / "best.pt"
    good = last.read_bytes()
    good_best = best.read_bytes()
    cfg.update(steps=3, save_every=2, eval_every=2 if fault == "metrics" else 3)
    if fault == "metrics":
        cfg["num_sanity_val_steps"] = 0  # inject the failure at scheduled validation
        original = cpt.reconstruction_metrics

        def invalid_metrics(*args):
            values = original(*args)
            values["model/mae"].fill_(float("nan"))
            return values

        monkeypatch.setattr(cpt, "reconstruction_metrics", invalid_metrics)
    else:
        step = torch.optim.AdamW.step

        def invalid_update(self, *args, **kwargs):
            step(self, *args, **kwargs)
            parameter = self.param_groups[0]["params"][-1]
            with torch.no_grad():
                if fault == "weights":
                    parameter.fill_(float("nan"))
                else:
                    self.state[parameter]["exp_avg"].fill_(float("inf"))

        monkeypatch.setattr(torch.optim.AdamW, "step", invalid_update)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        train(cfg, device, 0, 1, True)
    assert last.read_bytes() == good
    assert best.read_bytes() == good_best


def test_extended_run_preserves_initialization_and_original_lr_curve(cfg, tmp_path):
    cfg.update(warmup=0)
    device = torch.device("cpu")
    train(cfg, device, 0, 1, False)
    for steps in (2, 4):
        train({**cfg, "init": "unused.ckpt", "steps": steps}, device, 0, 1, True)
        state = torch.load(tmp_path / "run" / "last.pt", map_location="cpu", weights_only=True)
        assert state["config"]["init"] is None
        assert OmegaConf.load(tmp_path / "run" / "config.yaml").init is None
        assert state["schedule_steps"] == 1
        assert state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(cfg["lr"] * 0.1)
    assert cpt._learning_rate(100001, 5e-5, 1000, 100000) == pytest.approx(5e-6)


@pytest.mark.parametrize("fault", ["missing", "empty", "group", "slot", "step", "shape", "nan"])
def test_bad_optimizer_cannot_change_run_files(cfg, tmp_path, fault):
    device = torch.device("cpu")
    train(cfg, device, 0, 1, False)
    run = tmp_path / "run"
    last = run / "last.pt"
    checkpoint = torch.load(last, weights_only=True)
    optimizer = checkpoint["optimizer"]
    slot = next(iter(optimizer["state"].values()))
    if fault == "missing":
        checkpoint["optimizer"] = None
    elif fault == "empty":
        optimizer["state"].clear()
    elif fault == "group":
        optimizer["param_groups"][0]["params"].pop()
    elif fault == "slot":
        optimizer["state"].popitem()
    elif fault == "step":
        slot["step"].zero_()
    elif fault == "shape":
        slot["exp_avg"] = torch.zeros(1)
    else:
        slot["exp_avg_sq"].fill_(float("nan"))
    torch.save(checkpoint, last)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with pytest.raises((ValueError, FloatingPointError), match="optimizer|Non-finite"):
        train({**cfg, "steps": 2}, device, 0, 1, True)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


@pytest.mark.parametrize("saved_steps, requested", [(1, 35), (35, 1), (None, 35)])
def test_resume_rejects_changed_validation_steps_before_writing(
    cfg, tmp_path, saved_steps, requested
):
    device = torch.device("cpu")
    cfg["val_diffusion_steps"] = saved_steps or 1
    train(cfg, device, 0, 1, False)
    run = tmp_path / "run"
    last = run / "last.pt"
    if saved_steps is None:
        saved = torch.load(last, weights_only=True)
        del saved["config"]["val_diffusion_steps"]
        torch.save(saved, last)
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with pytest.raises(ValueError, match=f"val_diffusion_steps={cfg['val_diffusion_steps']}"):
        train({**cfg, "steps": 2, "val_diffusion_steps": requested}, device, 0, 1, True)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before
    train({**cfg, "steps": 2}, device, 0, 1, True)
    assert (
        torch.load(last, weights_only=True)["config"]["val_diffusion_steps"]
        == cfg["val_diffusion_steps"]
    )


@pytest.mark.parametrize("existing", [False, True], ids=["missing", "empty"])
def test_resume_starts_once_in_an_unused_directory(cfg, tmp_path, existing, capsys):
    output = tmp_path / "run"
    if existing:
        output.mkdir()
    device = torch.device("cpu")
    train(cfg, device, 0, 1, True)
    assert "starting a new run at step 1" in capsys.readouterr().out
    train({**cfg, "steps": 2}, device, 0, 1, True)
    assert "Resuming" in capsys.readouterr().out
    state = torch.load(output / "last.pt", weights_only=True)
    assert state["step"] == 2
    assert all(slot["step"] == 2 for slot in state["optimizer"]["state"].values())


def test_setup_and_restart_before_first_checkpoint(cfg, tmp_path):
    check_inputs(cfg)
    output = tmp_path / "run"
    assert not output.exists()
    train_set = Crops(cfg, True)
    assert train_set.groups[0][2] == [tmp_path / "EM" / "train.h5"]
    torch.testing.assert_close(train_set[11][1], train_set[11][1])
    with pytest.raises(FileExistsError, match="Unrelated"):
        train({**cfg, "output": str(tmp_path / "EM")}, torch.device("cpu"), 0, 1, False)
    output.mkdir()
    previous = cfg.copy()
    del previous["num_sanity_val_steps"]
    OmegaConf.save(previous, output / "config.yaml")
    partial = output / "last.pt.tmp"
    partial.write_bytes(b"incomplete")
    with pytest.raises(FileNotFoundError, match="No checkpoint"):
        train(cfg, torch.device("cpu"), 0, 1, True)
    assert partial.read_bytes() == b"incomplete"
    assert not (output / "last.pt").exists()
    train(cfg, torch.device("cpu"), 0, 1, False)
    assert (output / "last.pt").is_file()


def test_cpu_resume_rejects_conflicts_and_changed_inputs(cfg, tmp_path):
    output = tmp_path / "run"
    folder = tmp_path / "EM"
    output.mkdir()
    train(cfg, torch.device("cpu"), 0, 1, False)
    with pytest.raises(FileExistsError):
        train(cfg, torch.device("cpu"), 0, 1, False)
    cfg["steps"] = 2
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="Another training job"):
            train(cfg, torch.device("cpu"), 0, 1, True)
    finally:
        os.close(fd)
    with h5py.File(folder / "extra.h5", "w") as f:
        f.create_dataset("main", shape=(24, 24, 24), dtype="u1")
    with pytest.raises(ValueError, match="manifest"):
        train(cfg, torch.device("cpu"), 0, 1, True)
    (folder / "extra.h5").unlink()
    sidecar = folder / "train.h5.norm.json"
    sidecar.write_text('{"min": 20, "max": 230}')
    with pytest.raises(ValueError, match="manifest"):
        train(cfg, torch.device("cpu"), 0, 1, True)
    sidecar.unlink()
    train(cfg, torch.device("cpu"), 0, 1, True)
    state = torch.load(tmp_path / "run" / "last.pt", weights_only=True)
    assert state["step"] == 2
    assert all(v["step"] == 2 for v in state["optimizer"]["state"].values())

    events = EventAccumulator(cfg["output"]).Reload()
    assert set(events.Tags()["scalars"]) == {
        "train/loss",
        "train/native_mae",
        "train/seam",
        "train/invalid_fraction",
        "train/section_dropout_fraction",
        "train/lr",
        "val/mean_corrected_mae",
        "val/EM/invalid_fraction",
        "val/EM/native_input/mae",
        "val/EM/native_input/corrected_mae",
        "val/EM/native_input/rotation_mae",
    } | {
        f"val/EM/{method}/{metric}"
        for method in ("trilinear", "backprojection", "model", "corrected")
        for metric in ("mae", "psnr", "ssim")
    }
    val = events.Images("val/EM/input_above_prediction")[-1]
    training = events.Images("train/EM/input_above_prediction")[-1]
    assert val.step == training.step == 2
    assert val.width == training.width and training.height > val.height
