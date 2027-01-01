"""Publication order, best-model selection and failure safety."""

from pathlib import Path

import pytest
import torch

from voxeldit2.inference import load_model
from voxeldit2.iso4nm.callbacks.checkpoint import AtomicCheckpointIO
from voxeldit2.iso4nm.datasets import Crops
from voxeldit2.iso4nm.metrics import MONITOR, RECONSTRUCTION_MAE, reconstruction
from voxeldit2.iso4nm.modules import VoxelDiT2Module
from voxeldit2.train import main


def _validation_losses(monkeypatch, by_step):
    segment = VoxelDiT2Module._segmentation

    def controlled(self, *args, **kwargs):
        stats, panel = segment(self, *args, **kwargs)
        if not self.training:
            losses = (0, 0) if self.trainer.sanity_checking else by_step[self.global_step]
            stats = stats._replace(losses=stats.counts * stats.losses.new_tensor(losses))
        return stats, panel

    monkeypatch.setattr(VoxelDiT2Module, "_segmentation", controlled)


def test_newer_best_survives_resume_from_older_last(cfg, tmp_path, fit, monkeypatch):
    cfg["data"]["steps_per_epoch"] = 2
    cfg["trainer"].update(max_steps=4, num_sanity_val_steps=0)
    root = tmp_path / "run"
    save = AtomicCheckpointIO.save_checkpoint

    def interrupt(self, checkpoint, path, **kwargs):
        save(self, checkpoint, path, **kwargs)
        if Path(path).name == "best.ckpt":
            raise RuntimeError("test interruption")

    with monkeypatch.context() as patch:
        _validation_losses(patch, {2: (0.05, 0.15)})
        patch.setattr(AtomicCheckpointIO, "save_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="test interruption"):
            fit()
    assert torch.load(root / "last.ckpt", weights_only=True)["global_step"] == 1
    best = torch.load(root / "best.ckpt", weights_only=True)
    assert best["global_step"] == 2
    assert best["best_checkpoint"]["best_model_score"] == pytest.approx(0.1)
    previous = (root / "best.ckpt").read_bytes()
    _validation_losses(monkeypatch, {2: (0.3, 0.3), 4: (0.2, 0.2)})
    assert fit(resume=True).trainer.global_step == 4
    assert (root / "best.ckpt").read_bytes() == previous


def test_failed_native_save_cannot_truncate_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "last.ckpt"
    path.write_bytes(b"previous")

    def failed_save(state, tmp):
        tmp.write(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", failed_save)
    with pytest.raises(OSError, match="disk full"):
        AtomicCheckpointIO().save_checkpoint({}, path)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous"


def test_best_uses_mean_segmentation_loss_between_regular_saves_and_survives_resume(
    cfg, tmp_path, fit, monkeypatch
):
    cfg["data"]["steps_per_epoch"] = 1
    cfg["model"]["foreground_weight"] = 10.0
    # Sanity scores zero. Each head alone would choose a different step from their mean.
    _validation_losses(
        monkeypatch, {1: (0.01, 0.59), 2: (0.08, 0.12), 3: (0.39, 0.01), 4: (0.4, 0.4)}
    )
    run = tmp_path / "run"
    for end in (3, 4):
        fit(steps=end, resume=end == 4)
        best = torch.load(run / "best.ckpt", weights_only=True)
        assert best["global_step"] == 2
        assert best["best_checkpoint"]["monitor"] == MONITOR == "val/mean_segmentation_loss"
        assert best["best_checkpoint"]["best_model_score"] == pytest.approx(0.1)
        assert "optimizer_states" not in best
        assert load_model(run / "best.ckpt")[1] == 16
        assert torch.load(run / "last.ckpt", weights_only=True)["global_step"] == end


@pytest.mark.parametrize("fault", ["score", "monitor", "manifest"])
def test_resume_refuses_invalid_best_before_writing(fit, tmp_path, fault):
    fit()
    run = tmp_path / "run"
    best = torch.load(run / "best.ckpt", weights_only=True)
    if fault == "score":
        best["best_checkpoint"]["best_model_score"] = float("nan")
    elif fault == "monitor":
        best["best_checkpoint"]["monitor"] = RECONSTRUCTION_MAE
    else:
        best["JointDataModule"]["val"].clear()
    torch.save(best, run / "best.ckpt")
    before = {p.name: p.read_bytes() for p in run.iterdir()}
    with pytest.raises(ValueError, match="validation"):
        fit(steps=2, resume=True)
    assert {p.name: p.read_bytes() for p in run.iterdir()} == before


@pytest.mark.parametrize("fault", ["weights", "moments", "reconstruction", "segmentation"])
def test_failed_update_never_replaces_a_good_checkpoint(cfg, tmp_path, fit, monkeypatch, fault):
    cfg["data"]["steps_per_epoch"] = 2 if fault in ("reconstruction", "segmentation") else 3
    cfg["save_every"] = 2
    fit()
    last = tmp_path / "run" / "last.ckpt"
    best = tmp_path / "run" / "best.ckpt"
    good = last.read_bytes()
    good_best = best.read_bytes()
    if fault == "segmentation":
        _validation_losses(monkeypatch, {2: (0.1, float("nan"))})
    elif fault == "reconstruction":
        cfg["trainer"]["num_sanity_val_steps"] = 0  # inject at scheduled validation
        metrics = reconstruction.reconstruction_metrics

        def invalid_metrics(*args):
            values = metrics(*args)
            values["model/mae"].fill_(float("nan"))
            return values

        monkeypatch.setattr(reconstruction, "reconstruction_metrics", invalid_metrics)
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
        fit(steps=3, resume=True)
    assert last.read_bytes() == good
    assert best.read_bytes() == good_best


def test_setup_and_restart_before_first_checkpoint(cfg, tmp_path, fit):
    with pytest.raises(SystemExit) as checked:
        main({"fit": {**cfg, "check": True}})
    assert checked.value.code == 0
    output = tmp_path / "run"
    assert not output.exists()
    train_set = Crops({**cfg["data"], "crop": 16, "seed": 42}, True)
    assert train_set.groups[0][2] == [tmp_path / "EM" / "train.h5"]
    first, replay = train_set[11], train_set[11]
    torch.testing.assert_close(first.raw, replay.raw)
    torch.testing.assert_close(first.targets, replay.targets)
    with pytest.raises(FileExistsError, match="Nonempty"):
        trainer = {**cfg["trainer"], "default_root_dir": str(tmp_path / "EM")}
        main({"fit": {**cfg, "trainer": trainer}})
    output.mkdir()
    partial = output / "last.ckpt.tmp"
    partial.write_bytes(b"incomplete")
    with pytest.raises(FileNotFoundError):
        fit(resume=True)
    with pytest.raises(FileExistsError):
        fit()
    assert partial.read_bytes() == b"incomplete"
    assert not (output / "last.ckpt").exists()
