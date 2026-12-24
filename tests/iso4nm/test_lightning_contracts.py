"""Integration contracts that must hold with Lightning's CLI and programmatic API."""

from pathlib import Path

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import CSVLogger

from voxeldit2.iso4nm.datasets import CPTDataModule, CropBatch
from voxeldit2.iso4nm.metrics import MONITOR
from voxeldit2.iso4nm.modules import VoxelDiT2CPTModule, cpt
from voxeldit2.train import main


def test_bare_trainer_initializes_once_and_reuses_loader_without_repeating_crops(
    cfg, tmp_path, monkeypatch
):
    seen, loaded = [], []

    class Observe(pl.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            assert isinstance(batch, CropBatch)
            assert len(batch.section_axes) == len(batch.raw)
            assert all(type(axis) is int for axis in batch.section_axes)
            seen.append(batch.raw.clone())

    def load(model, path):
        loaded.append(path)
        return path

    monkeypatch.setattr(cpt, "load_pixeldit2", load)
    cfg["model"]["init"] = "local-ema.ckpt"
    cfg["data"]["steps_per_epoch"] = 1
    data = CPTDataModule(**cfg["data"], crop=16, seed=42)
    model = VoxelDiT2CPTModule(**cfg["model"])
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        default_root_dir=tmp_path,
        max_epochs=2,
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=CSVLogger(tmp_path),
        log_every_n_steps=1,
        callbacks=[Observe()],
    )
    trainer.fit(model, datamodule=data)
    assert loaded == ["local-ema.ckpt"] and trainer.global_step == 2
    for index, actual in enumerate(seen):
        torch.testing.assert_close(actual, data.train_set[index].raw)
    assert not torch.equal(*seen)
    assert "train/native_mae" in trainer.callback_metrics
    assert "train/native_mae" in (Path(trainer.logger.log_dir) / "metrics.csv").read_text()


def test_epoch_limit_saves_final_optimizer_and_logs_after_validation(
    cfg, tmp_path, fit, events, visits
):
    cfg["trainer"].update(max_steps=10, max_epochs=1)
    cfg["data"]["steps_per_epoch"] = 3
    job = fit()
    root = tmp_path / "run"
    state = torch.load(root / "last.ckpt", weights_only=True)
    assert job.trainer.global_step == state["global_step"] == 3
    assert state["lr_schedulers"][0]["last_epoch"] == 3
    assert torch.load(root / "best.ckpt", weights_only=True)["global_step"] == 3
    assert [e.step for e in events().Scalars("train/loss")] == [1, 3]
    cfg["trainer"]["max_epochs"] = 2
    assert fit(steps=4, resume=True).trainer.global_step == 4
    assert [index for split, index in visits if split == "train"] == list(range(4))
    assert sorted(e.step for e in events().Scalars(MONITOR)) == [3, 4]


def test_reused_loader_validates_the_last_partial_epoch(cfg, fit, events, visits):
    cfg["trainer"]["reload_dataloaders_every_n_epochs"] = 0
    cfg["data"]["steps_per_epoch"] = 3
    fit(steps=5)
    assert [index for split, index in visits if split == "train"] == list(range(5))
    assert [e.step for e in events().Scalars(MONITOR)] == [3, 5]


def test_early_stopping_can_monitor_named_train_metrics(cfg, tmp_path, fit, events):
    cfg["trainer"].update(
        max_steps=10,
        callbacks=[
            {
                "class_path": "pytorch_lightning.callbacks.EarlyStopping",
                "init_args": {"monitor": "train/native_mae", "min_delta": 5, "patience": 0},
            }
        ],
    )
    cfg["data"]["steps_per_epoch"] = 2
    job = fit()
    assert job.trainer.global_step == 4
    assert torch.load(tmp_path / "run/last.ckpt", weights_only=True)["global_step"] == 4
    assert fit(steps=5, resume=True).trainer.global_step == 5
    assert sorted(e.step for e in events().Scalars(MONITOR)) == [2, 4, 5]


def test_custom_logger_and_additional_checkpoint_do_not_override_cpt_ranking(cfg, tmp_path, fit):
    root = tmp_path / "run"
    cfg["data"]["steps_per_epoch"] = 1
    cfg["trainer"]["logger"] = {
        "class_path": "pytorch_lightning.loggers.CSVLogger",
        "init_args": {"save_dir": str(tmp_path / "csv")},
    }
    cfg["trainer"]["callbacks"] = {
        "class_path": "pytorch_lightning.callbacks.ModelCheckpoint",
        "init_args": {
            "dirpath": str(tmp_path / "secondary"),
            "filename": "raw",
            "monitor": "val/EM/model/mae",
            "save_weights_only": True,
        },
    }
    job = fit()
    assert isinstance(job.trainer.logger, CSVLogger)
    assert (tmp_path / "secondary/raw.ckpt").is_file()
    assert "train/native_mae" in (Path(job.trainer.logger.log_dir) / "metrics.csv").read_text()
    assert not list(root.glob("events.*"))
    state = torch.load(root / "best.ckpt", weights_only=True)
    assert state["best_checkpoint"]["monitor"] == MONITOR
    assert fit(steps=2, resume=True).trainer.global_step == 2


@pytest.mark.parametrize("precision", ["64-true", "bf16-true", "16-mixed"])
def test_unsupported_precision_rejected_before_preflight(cfg, precision, monkeypatch):
    monkeypatch.setattr("voxeldit2.train.check_inputs", lambda *_: pytest.fail("read data"))
    cfg["trainer"]["precision"] = precision
    with pytest.raises(ValueError, match="bf16-mixed"):
        main({"fit": {**cfg, "check": True}})


def test_conflicting_checkpoint_io_is_rejected(cfg, fit):
    cfg["trainer"]["plugins"] = [{"class_path": "pytorch_lightning.plugins.io.TorchCheckpointIO"}]
    with pytest.raises(ValueError, match="atomic local CheckpointIO"):
        fit()
