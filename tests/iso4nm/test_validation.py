"""Fixed held-out views, Lightning sanity checks and reconstruction scores."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from voxeldit2.inference import load_model
from voxeldit2.iso4nm.callbacks import tensorboard
from voxeldit2.iso4nm.datasets import CPTDataModule, CropBatch, Crops
from voxeldit2.iso4nm.metrics import MONITOR, reconstruction, reconstruction_metrics
from voxeldit2.iso4nm.modules import cpt
from voxeldit2.iso4nm.transforms import (
    FINE,
    clean_lift,
    match_measurements,
    measured,
    native_shape,
)
from voxeldit2.train import main


@pytest.mark.parametrize("world", [3, 10])
def test_disjoint_resumed_training_and_uneven_validation_shards(cfg, world):
    data = CPTDataModule(**cfg["data"], crop=16, seed=42)
    data.setup("fit")
    batches, views, sanity = [], [], []
    for rank in range(world):
        data.trainer = SimpleNamespace(
            world_size=world,
            global_rank=rank,
            global_step=2,
            max_steps=5,
            current_epoch=0,
            strategy=SimpleNamespace(root_device=torch.device("cpu")),
        )
        loader = data.train_dataloader()
        assert len(loader) == 5
        batches.extend(loader.sampler)
        _, count, shard = data.validation_group(0)
        assert count == 8
        views.extend(v[0] for v in shard)
        sanity.extend(v[0] for v in data.validation_group(0, sanity=True)[2])
    assert sorted(batches) == list(range(2 * world, 5 * world))
    assert sorted(views) == list(range(8))
    assert sanity == list(range(min(world, 8)))


def test_preflight_and_validation_use_identical_fixed_views(cfg, visits, fit):
    with pytest.raises(SystemExit) as exit_info:
        main({"fit": {**cfg, "check": True}})
    assert exit_info.value.code == 0
    assert visits == [("val", i) for i in range(8)]
    visits.clear()
    fit()
    assert [i for split, i in visits if split == "val"] == [0, *range(8)]


def test_sanity_checks_two_groups_before_training_and_resume(cfg, tmp_path, visits, fit, events):
    for name in ("EM2", "EM3"):
        (tmp_path / name).symlink_to(tmp_path / "EM", target_is_directory=True)
        cfg["data"]["datasets"][name] = cfg["data"]["datasets"]["EM"]
    for step in (1, 2):
        visits.clear()
        fit(steps=step, resume=step > 1)
        assert visits[:3] == [("val", 0), ("val", 1), ("train", step - 1)]
        assert len(visits[3:]) == 24
    log = events()
    assert sorted(e.step for e in log.Scalars("val/EM/model/mae")) == [1, 2]
    means = log.Scalars(MONITOR)
    assert sorted(e.step for e in means) == [1, 2]
    for i, event in enumerate(means):
        scores = [
            log.Scalars(f"val/{name}/corrected/mae")[i].value for name in cfg["data"]["datasets"]
        ]
        assert event.value == pytest.approx(np.mean(scores))


def test_failed_sanity_check_stops_before_training_or_writes(fit, tmp_path, monkeypatch):
    def invalid_prediction(model, state, t, spacing):
        return torch.full_like(state, float("nan"))

    monkeypatch.setattr("voxeldit2.iso4nm.inference.predict.predict_clean", invalid_prediction)
    monkeypatch.setattr(
        cpt, "flow_loss", lambda *args, **kwargs: pytest.fail("Training started before validation")
    )
    with pytest.raises(FloatingPointError, match="Non-finite validation metrics"):
        fit()
    assert not any((tmp_path / "run").iterdir())


def test_validate_and_inference_do_not_require_initializer_or_write(cfg, tmp_path, fit):
    job = fit()
    run = tmp_path / "run"
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    cfg["model"]["init"] = "unavailable.ckpt"
    validation = main({"validate": {**cfg, "ckpt_path": str(run / "best.ckpt")}})
    torch.testing.assert_close(
        validation.trainer.callback_metrics[MONITOR], job.trainer.callback_metrics[MONITOR]
    )
    (tmp_path / "EM").rename(tmp_path / "hidden")
    for filename in ("last.ckpt", "best.ckpt"):
        model, crop = load_model(run / filename)
        assert crop == 16
        torch.testing.assert_close(model.state_dict(), job.model.model.state_dict())
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


@pytest.mark.parametrize("steps", [35, 3])
def test_validation_runs_full_trajectory_for_both_inputs_and_logs_final_volume(
    cfg, fit, monkeypatch, steps
):
    times, panels, corrected = [], [], []

    def probe(model, state, t, spacing):
        times.append(t)
        return torch.full_like(state, t)

    def project(pred, samples, pitch, *, valid):
        assert pred.eq(1 / steps).all()
        corrected.append(match_measurements(pred, samples, pitch, valid=valid))
        return corrected[-1]

    def record_panel(writer, step, stage, name, rows, **kwargs):
        if stage == "val":
            panels.append(rows)

    monkeypatch.setattr("voxeldit2.iso4nm.inference.predict.predict_clean", probe)
    monkeypatch.setattr(reconstruction, "backprojection", lambda x, *_: x)
    monkeypatch.setattr(reconstruction, "match_measurements", project)
    monkeypatch.setattr(tensorboard, "log_panel", record_panel)
    cfg["model"]["val_diffusion_steps"] = steps
    fit()
    # One sanity and eight fixed views with degraded, native and rotated native inputs.
    assert times == [i / steps for i in range(steps, 0, -1)] * 27
    assert len(corrected) == 18 and len(panels) == 1
    label, detail, output = panels[0][1]
    assert label == "Denoised output" and f"{steps} Euler steps" in detail
    assert "Corrected" in detail
    assert torch.equal(output[:, :16], (corrected[2][0, 0, 8] * 255).round().byte())


def test_validation_cannot_correct_with_hidden_detail_or_interpolated_means(
    cfg, fit, events, monkeypatch
):
    # Both targets have identical 8 nm averages, but different within-cell detail.
    base = torch.tensor([0.375, 0.375, 0.625, 0.625]).repeat(4).expand(1, 1, 16, 16, 16)
    detail = torch.tensor([-0.125, 0.125]).repeat(8)
    original = Crops.__getitem__
    errors = []

    def paired_crops(self, index):
        if self.training:
            return original(self, index)
        return CropBatch("EM", base + (index % 2) * detail, FINE, (4, 4, 8), None, (0,))

    def compare(candidates, raw, spacing, valid):
        assert not torch.equal(candidates["trilinear"], base)
        torch.testing.assert_close(candidates["corrected"], base)
        result = reconstruction_metrics(candidates, raw, spacing, valid)
        errors.append(result["corrected/mae"].item())
        return result

    monkeypatch.setattr(Crops, "__getitem__", paired_crops)
    monkeypatch.setattr(
        reconstruction, "reconstruct", lambda model, x, pitch, steps: torch.full_like(x, 0.25)
    )
    monkeypatch.setattr(reconstruction, "reconstruction_metrics", compare)
    cfg["trainer"]["num_sanity_val_steps"] = 0
    fit()
    assert errors == [0, 0.125] * 4
    log = events()
    assert log.Scalars("val/EM/native_input/corrected_mae")[0].value == 0
    assert log.Scalars("val/EM/native_input/rotation_mae")[0].value == 0
    assert log.Scalars(MONITOR)[0].value == 0.0625


def test_bf16_keeps_fractional_projection_and_scores_in_float32():
    pitch = (30, 6, 6)
    raw = torch.rand(1, 1, *native_shape(30, pitch)).mul_(0.8).add_(0.1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        volume = clean_lift(raw, pitch, 30)
        projected, target = measured(volume, raw, pitch)
        metrics = reconstruction_metrics({"model": volume}, raw, pitch)
    assert volume.dtype == projected.dtype == torch.float32
    torch.testing.assert_close(projected, target, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(metrics["model/ssim"], torch.tensor(1.0))


def test_empty_validation_support_is_not_a_perfect_score():
    raw = torch.zeros(1, 1, 10, 24, 24)
    raw[:, :, -1] = 0.8  # Only the partial edge cell lies above the normalization floor.
    with pytest.raises(ValueError, match="SSIM window"):
        reconstruction_metrics({"model": torch.ones(1, 1, 24, 24, 24)}, raw, (10, 4, 4))
    raw = torch.rand(1, 1, 8, 8, 8)
    raw[:, :, ::2] = 0
    with pytest.raises(ValueError, match="SSIM window"):
        reconstruction_metrics({"model": raw}, raw, FINE)
