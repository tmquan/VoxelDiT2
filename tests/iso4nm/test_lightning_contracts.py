"""Integration contracts that must hold with Lightning's CLI and programmatic API."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import pytorch_lightning as pl
import torch
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import default_convert

from voxeldit2.iso4nm.datasets import CPTDataModule, CropBatch, Crops
from voxeldit2.iso4nm.datasets.lazy import ByteBatch, Candidates
from voxeldit2.iso4nm.metrics import MONITOR
from voxeldit2.iso4nm.modules import VoxelDiT2CPTModule, cpt
from voxeldit2.train import main


@pytest.mark.parametrize(
    "accelerator,workers",
    [
        ("cpu", 0),
        ("cpu", 1),
        pytest.param(
            "gpu", 1, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_bare_trainer_initializes_once_and_reuses_loader_without_repeating_crops(
    cfg, tmp_path, monkeypatch, accelerator, workers
):
    seen, loaded, validation_reads = [], [], []

    class Observe(pl.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            assert trainer.train_dataloader.persistent_workers == (workers > 0)
            assert isinstance(batch, CropBatch)
            assert len(batch.section_axes) == len(batch.raw)
            assert all(type(axis) is int for axis in batch.section_axes)
            assert batch.raw.device == pl_module.device and batch.raw.dtype == torch.float32
            seen.append(batch.raw.cpu().clone())

        def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            for index, crop in batch[2]:
                assert crop.raw.device == pl_module.device
                assert torch.equal(crop.raw.cpu(), data.val_set[index].raw)

    def load(model, path):
        loaded.append(path)
        return path

    read = Crops.read_candidates

    def record(crops, index):
        if not crops.training:
            validation_reads.append(index)
        return read(crops, index)

    monkeypatch.setattr(Crops, "read_candidates", record)
    monkeypatch.setattr(cpt, "load_pixeldit2", load)
    cfg["model"]["init"] = "local-ema.ckpt"
    cfg["data"].update(steps_per_epoch=1, workers=workers)
    data = CPTDataModule(**cfg["data"], crop=16, seed=42)
    model = VoxelDiT2CPTModule(**cfg["model"])
    trainer = pl.Trainer(
        accelerator=accelerator,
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
    if accelerator == "gpu":
        assert validation_reads == list(range(8))  # sanity and both epochs share fixed views
        assert not data._val_cache
    for index, actual in enumerate(seen):
        assert torch.equal(actual, data.train_set[index].raw)
    assert not torch.equal(*seen)
    assert "train/native_mae" in trainer.callback_metrics
    assert "train/native_mae" in (Path(trainer.logger.log_dir) / "metrics.csv").read_text()


@pytest.mark.parametrize(
    "workers,reload_every,persistent", [(0, 0, False), (1, 0, True), (1, 1, False)]
)
def test_cuda_workers_only_return_native_bytes_and_calibration_runs_after_transfer(
    cfg, tmp_path, workers, reload_every, persistent
):
    (tmp_path / "EM/train.h5.norm.json").write_text('{"min": 10.5, "max": 239.5}')
    cfg["data"]["workers"] = workers
    data = CPTDataModule(**cfg["data"], crop=16, seed=42)
    data.setup("fit")
    data.trainer = SimpleNamespace(
        world_size=1,
        global_rank=0,
        strategy=SimpleNamespace(root_device=torch.device("cuda")),
        reload_dataloaders_every_n_epochs=reload_every,
    )
    loader = data.train_dataloader()
    assert loader.pin_memory and loader.persistent_workers is persistent
    candidates = default_convert(loader.dataset[7])
    assert isinstance(candidates, Candidates)
    assert all(x.device.type == "cpu" and x.dtype == torch.uint8 for x in candidates.images)
    # Exercise the same tensor path on CPU-only CI.
    packed = data.train_set.prepare(candidates, "cpu")
    assert isinstance(packed, ByteBatch) and packed.crop.raw.dtype == torch.uint8
    expected = (packed.crop.raw.float().sub_(10.5) / 229).clamp(0, 1)
    batch = data.on_after_batch_transfer(packed, 0)
    assert isinstance(batch, CropBatch) and torch.equal(batch.raw, expected)
    assert torch.equal(batch.raw, data.train_set[7].raw)
    assert batch.valid is packed.crop.valid and batch.section_axes == packed.crop.section_axes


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
