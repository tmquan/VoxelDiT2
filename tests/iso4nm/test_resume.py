"""Joint restart parity, input identity and protection against invalid updates."""

import fcntl
import os
from pathlib import Path

import h5py
import pytest
import torch

from voxeldit2.iso4nm.callbacks.checkpoint import AtomicCheckpointIO
from voxeldit2.iso4nm.metrics import MONITOR, RECONSTRUCTION_MAE
from voxeldit2.iso4nm.modules.joint import lr_factor


def _run_files(run):
    return {p.name: p.read_bytes() for p in run.glob("*")}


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
    for tag in (MONITOR, RECONSTRUCTION_MAE, "val/EM/native_input/mae"):
        assert sorted(e.step for e in log.Scalars(tag)) == [1, 2, 4, 5]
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
    reference = events()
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
    assert (root / "best.ckpt").is_file()
    actual = torch.load(root / "last.ckpt", weights_only=True)
    assert [i for split, i in visits if split == "train"] == list(range(7))
    log = events()
    assert sorted(s.step for s in log.Scalars(MONITOR)) == [5, 7]
    for tag in ("train/lr", MONITOR, RECONSTRUCTION_MAE):
        assert sorted((s.step, s.value) for s in log.Scalars(tag)) == [
            (s.step, s.value) for s in reference.Scalars(tag)
        ]
    for key in ("state_dict", "optimizer_states", "lr_schedulers"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


def test_resume_keeps_masking_protocol(cfg, fit, tmp_path):
    fit()
    run = tmp_path / "run"
    before = _run_files(run)
    cfg["model"]["section_dropout"] = 0.0
    with pytest.raises(ValueError, match="section_dropout"):
        fit(steps=3, resume=True)
    assert _run_files(run) == before


def test_extended_run_preserves_config_and_original_lr_curve(cfg, tmp_path, fit):
    cfg["model"]["warmup"] = 0
    fit()
    run = tmp_path / "run"
    config = (run / "config.yaml").read_bytes()
    for steps in (2, 4):
        fit(steps=steps, resume=True)
        state = torch.load(run / "last.ckpt", weights_only=True)
        assert (run / "config.yaml").read_bytes() == config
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
    before = _run_files(run)
    with pytest.raises((ValueError, FloatingPointError), match="optimizer|Non-finite"):
        fit(steps=2, resume=True)
    assert _run_files(run) == before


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
    before = _run_files(root)
    with pytest.raises(ValueError, match="learning rate|gradient_clip_val|precision"):
        fit(steps=2, resume=True)
    assert _run_files(root) == before


@pytest.mark.parametrize("saved_steps, requested", [(1, 35), (35, 1)])
def test_resume_rejects_changed_validation_steps_before_writing(
    cfg, fit, tmp_path, saved_steps, requested
):
    cfg["model"]["val_diffusion_steps"] = saved_steps
    fit()
    run = tmp_path / "run"
    last = run / "last.ckpt"
    before = _run_files(run)
    cfg["model"]["val_diffusion_steps"] = requested
    with pytest.raises(ValueError, match=f"val_diffusion_steps={saved_steps}"):
        fit(steps=2, resume=True)
    assert _run_files(run) == before
    cfg["model"]["val_diffusion_steps"] = saved_steps
    fit(steps=2, resume=True)
    assert (
        torch.load(last, weights_only=True)["hyper_parameters"]["val_diffusion_steps"]
        == saved_steps
    )


@pytest.mark.parametrize("existing", ["missing", "empty", "best_only"])
def test_missing_resume_path_never_restarts_silently(fit, tmp_path, existing):
    output = tmp_path / "run"
    if existing == "empty":
        output.mkdir()
    elif existing == "best_only":
        fit()
        assert (output / "best.ckpt").is_file()
        (output / "last.ckpt").unlink()
    before = _run_files(output)
    with pytest.raises(FileNotFoundError, match="last.ckpt"):
        fit(steps=2, resume=True)
    assert output.exists() == (existing != "missing")
    assert _run_files(output) == before


def test_cpu_resume_rejects_conflicts_and_changed_inputs(cfg, tmp_path, fit, events, capsys):
    output = tmp_path / "run"
    folder = tmp_path / "EM"
    output.mkdir()
    fit()
    before = _run_files(output)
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
    assert _run_files(output) == before
    fit(resume=True)
    assert "Resuming" in capsys.readouterr().out
    state = torch.load(output / "last.ckpt", weights_only=True)
    assert state["global_step"] == 2
    assert state["JointDataModule"]["train"][0][1]["label"]["path"] == "labels/train.h5"
    assert all(v["step"] == 2 for v in state["optimizer_states"][0]["state"].values())

    log = events()
    segmentation = {
        f"{prefix}/{metric}"
        for prefix in ("train", "val", "val/EM")
        for metric in (
            "foreground_loss",
            "foreground_dice",
            "foreground_seam",
            "medial_loss",
            "medial_mae",
            "medial_seam",
        )
    }
    assert set(log.Tags()["scalars"]) == {
        "train/loss",
        "train/reconstruction_loss",
        "train/reconstruction_shift_mae",
        "train/foreground_shift_mae",
        "train/medial_shift_mae",
        "train/native_mae",
        "train/seam",
        "train/invalid_fraction",
        "train/section_dropout_fraction",
        "train/lr",
        MONITOR,
        RECONSTRUCTION_MAE,
        "val/EM/invalid_fraction",
        "val/EM/native_input/mae",
        "val/EM/native_input/corrected_mae",
        "val/EM/native_input/rotation_mae",
    } | segmentation | {
        f"val/EM/{method}/{metric}"
        for method in ("trilinear", "backprojection", "model", "corrected")
        for metric in ("mae", "psnr", "ssim")
    }
    val = max(log.Images("val/EM/input_above_prediction"), key=lambda e: e.step)
    training = max(log.Images("train/EM/input_above_prediction"), key=lambda e: e.step)
    assert val.step == training.step == 2
    assert val.width == training.width and training.height > val.height


@pytest.mark.parametrize("name", ["last.ckpt", "best.ckpt"])
@pytest.mark.parametrize(
    "fault, error",
    [
        ("absent", "native joint Lightning checkpoint"),
        ("missing", "joint checkpoint hyperparameters"),
        ("extra", "joint checkpoint hyperparameters"),
        ("incompatible", "Resume config changed: medial_weight"),
    ],
)
def test_resume_rejects_invalid_joint_hyperparameters_before_writing(
    tmp_path, fit, name, fault, error
):
    fit()
    run = tmp_path / "run"
    path = run / name
    checkpoint = torch.load(path, weights_only=True)
    if fault == "absent":
        del checkpoint["hyper_parameters"]
    elif fault == "missing":
        del checkpoint["hyper_parameters"]["mae_weight"]
    elif fault == "extra":
        checkpoint["hyper_parameters"]["unexpected"] = True
    else:
        checkpoint["hyper_parameters"]["medial_weight"] += 1
    torch.save(checkpoint, path)
    if name == "best.ckpt" and fault != "absent":
        error = "Incompatible validation checkpoint"
    before = _run_files(run)
    with pytest.raises(ValueError, match=error):
        fit(steps=2, resume=True)
    assert _run_files(run) == before
