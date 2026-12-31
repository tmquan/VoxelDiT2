"""CPT restart parity, input identity and protection against invalid updates."""

import fcntl
import os
from pathlib import Path

import h5py
import pytest
import torch
import yaml

from voxeldit2.iso4nm.callbacks.checkpoint import AtomicCheckpointIO
from voxeldit2.iso4nm.metrics import MONITOR
from voxeldit2.iso4nm.modules.cpt import lr_factor


def test_resume_mid_epoch_keeps_absolute_crops_validation_and_saves(
    cfg, fit, events, visits, capsys
):
    cfg["data"]["steps_per_epoch"] = 2
    cfg["save_every"] = 3
    fit()
    fit(steps=5, resume=True)
    assert [i for split, i in visits if split == "train"] == list(range(5))
    log = events()
    # Same-second TensorBoard files can be read in filename order (.10 before .9).
    assert sorted(e.step for e in log.Scalars("val/EM/native_input/mae")) == [1, 2, 4, 5]
    assert sorted(e.step for e in log.Images("train/EM/input_above_prediction")) == [1, 2, 4, 5]
    stdout, display = capsys.readouterr()
    assert [line.split()[-1] for line in stdout.splitlines() if line.startswith("Saved ")] == [
        "1",
        "3",
        "5",
    ]
    assert "\x1b" not in stdout and "Epoch" not in display


@pytest.mark.parametrize("stop", [2, 5, 6])
def test_interrupted_native_resume_matches_uninterrupted_fit(
    cfg, tmp_path, fit, visits, events, monkeypatch, stop
):
    cfg["trainer"].update(max_steps=7, log_every_n_steps=1)
    cfg["data"]["steps_per_epoch"] = 5
    cfg["model"]["warmup"] = 2
    cfg["save_every"] = stop
    fit()
    expected = torch.load(tmp_path / "run" / "last.ckpt", weights_only=True)
    reference_lr = [(s.step, s.value) for s in events().Scalars("train/lr")]
    assert [i for split, i in visits if split == "train"] == list(range(7))
    visits.clear()
    root = tmp_path / "resumed"
    cfg["trainer"]["default_root_dir"] = str(root)
    save = AtomicCheckpointIO.save_checkpoint

    def interrupt(self, checkpoint, path, **kwargs):
        save(self, checkpoint, path, **kwargs)
        if checkpoint["global_step"] == stop and Path(path).name == "last.ckpt":
            raise RuntimeError("test interruption")

    with monkeypatch.context() as patch:
        patch.setattr(AtomicCheckpointIO, "save_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="test interruption"):
            fit()
    assert (root / "best.ckpt").exists() == (stop >= 5)
    fit(resume=True)
    actual = torch.load(root / "last.ckpt", weights_only=True)
    assert [i for split, i in visits if split == "train"] == list(range(7))
    log = events()
    assert sorted(s.step for s in log.Scalars(MONITOR)) == [5, 7]
    assert sorted((s.step, s.value) for s in log.Scalars("train/lr")) == reference_lr
    for key in ("state_dict", "optimizer_states", "lr_schedulers"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


def test_resume_keeps_masking_protocol(cfg, fit):
    fit()
    cfg["model"]["section_dropout"] = 0.0
    with pytest.raises(ValueError, match="section_dropout"):
        fit(steps=3, resume=True)


def test_extended_run_preserves_initialization_and_original_lr_curve(cfg, tmp_path, fit):
    cfg["model"]["warmup"] = 0
    fit()
    cfg["model"]["init"] = "unused.ckpt"
    for steps in (2, 4):
        fit(steps=steps, resume=True)
        state = torch.load(tmp_path / "run" / "last.ckpt", map_location="cpu", weights_only=True)
        assert state["hyper_parameters"]["init"] is None
        assert (
            yaml.safe_load((tmp_path / "run" / "config.yaml").read_text())["model"]["init"] is None
        )
        assert state["schedule_steps"] == 1
        assert state["optimizer_states"][0]["param_groups"][0]["lr"] == pytest.approx(
            cfg["model"]["lr"] * 0.1
        )
    assert lr_factor(100001, 1000, 100000) == pytest.approx(0.1)


@pytest.mark.parametrize("fault", ["missing", "empty", "group", "slot", "step", "shape", "nan"])
def test_bad_optimizer_cannot_change_run_files(fit, tmp_path, fault):
    fit()
    run = tmp_path / "run"
    last = run / "last.ckpt"
    checkpoint = torch.load(last, weights_only=True)
    optimizer = checkpoint["optimizer_states"][0]
    slot = next(iter(optimizer["state"].values()))
    if fault == "missing":
        checkpoint["optimizer_states"].clear()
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
        fit(steps=2, resume=True)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


@pytest.mark.parametrize("field", ["lr", "base_lrs", "_last_lr", "gradient_clip_val", "precision"])
def test_inconsistent_resume_settings_fail_before_output_changes(cfg, tmp_path, fit, field):
    fit()
    root = tmp_path / "run"
    last = root / "last.ckpt"
    state = torch.load(last, weights_only=True)
    if field == "gradient_clip_val":
        cfg["trainer"][field] = 0.1
    elif field == "precision":
        cfg["trainer"][field] = "bf16-mixed"
    elif field == "lr":
        state["optimizer_states"][0]["param_groups"][0]["lr"] = 0.0
    else:
        state["lr_schedulers"][0][field] = [0.0]
    torch.save(state, last)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(ValueError, match="learning rate|gradient_clip_val|precision"):
        fit(steps=2, resume=True)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


@pytest.mark.parametrize("saved_steps, requested", [(1, 35), (35, 1)])
def test_resume_rejects_changed_validation_steps_before_writing(
    cfg, fit, tmp_path, saved_steps, requested
):
    cfg["model"]["val_diffusion_steps"] = saved_steps
    fit()
    run = tmp_path / "run"
    last = run / "last.ckpt"
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    cfg["model"]["val_diffusion_steps"] = requested
    with pytest.raises(ValueError, match=f"val_diffusion_steps={saved_steps}"):
        fit(steps=2, resume=True)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before
    cfg["model"]["val_diffusion_steps"] = saved_steps
    fit(steps=2, resume=True)
    assert (
        torch.load(last, weights_only=True)["hyper_parameters"]["val_diffusion_steps"]
        == saved_steps
    )


@pytest.mark.parametrize("existing", [False, True], ids=["missing", "empty"])
def test_missing_resume_path_never_restarts_silently(fit, tmp_path, existing, capsys):
    output = tmp_path / "run"
    if existing:
        output.mkdir()
    with pytest.raises(FileNotFoundError):
        fit(resume=True)
    fit()
    fit(steps=2, resume=True)
    assert "Resuming" in capsys.readouterr().out
    state = torch.load(output / "last.ckpt", weights_only=True)
    assert state["global_step"] == 2
    assert all(slot["step"] == 2 for slot in state["optimizer_states"][0]["state"].values())


def test_cpu_resume_rejects_conflicts_and_changed_inputs(cfg, tmp_path, fit, events):
    output = tmp_path / "run"
    folder = tmp_path / "EM"
    output.mkdir()
    fit()
    with pytest.raises(FileExistsError):
        fit()
    cfg["trainer"]["max_steps"] = 2
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="Another training job"):
            fit(resume=True)
    finally:
        os.close(fd)
    with h5py.File(folder / "extra.h5", "w") as f:
        f.create_dataset("main", shape=(24, 24, 24), dtype="u1")
    with pytest.raises(ValueError, match="manifest"):
        fit(resume=True)
    (folder / "extra.h5").unlink()
    sidecar = folder / "train.h5.norm.json"
    sidecar.write_text('{"min": 20, "max": 230}')
    with pytest.raises(ValueError, match="manifest"):
        fit(resume=True)
    sidecar.unlink()
    fit(resume=True)
    state = torch.load(output / "last.ckpt", weights_only=True)
    assert state["global_step"] == 2
    assert all(v["step"] == 2 for v in state["optimizer_states"][0]["state"].values())

    log = events()
    assert set(log.Tags()["scalars"]) == {
        "train/loss",
        "train/native_mae",
        "train/seam",
        "train/invalid_fraction",
        "train/section_dropout_fraction",
        "train/lr",
        MONITOR,
        "val/EM/invalid_fraction",
        "val/EM/native_input/mae",
        "val/EM/native_input/corrected_mae",
        "val/EM/native_input/rotation_mae",
    } | {
        f"val/EM/{method}/{metric}"
        for method in ("trilinear", "backprojection", "model", "corrected")
        for metric in ("mae", "psnr", "ssim")
    }
    val = max(log.Images("val/EM/input_above_prediction"), key=lambda e: e.step)
    training = max(log.Images("train/EM/input_above_prediction"), key=lambda e: e.step)
    assert val.step == training.step == 2
    assert val.width == training.width and training.height > val.height


@pytest.mark.parametrize("changed", [False, True])
def test_resume_reads_checkpoints_saved_before_reconstruction_weights_were_options(
    cfg, tmp_path, fit, changed
):
    fit()
    for name in ("last.ckpt", "best.ckpt"):
        path = tmp_path / "run" / name
        ckpt = torch.load(path, weights_only=True)
        for key in ("mse_weight", "mae_weight", "reconstruction_seam_weight"):
            del ckpt["hyper_parameters"][key]
        torch.save(ckpt, path)
    if changed:
        cfg["model"]["mae_weight"] = 0.2
        with pytest.raises(ValueError, match="Resume config changed|Incompatible validation"):
            fit(steps=2, resume=True)
    else:
        fit(steps=2, resume=True)
        saved = torch.load(tmp_path / "run" / "last.ckpt", weights_only=True)
        assert saved["global_step"] == 2 and saved["hyper_parameters"]["mae_weight"] == 0.1
