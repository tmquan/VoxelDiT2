"""Training and validation previews, scalar windows and terminal output."""

import sys
from collections import Counter
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from pytorch_lightning.callbacks import RichProgressBar
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import SingleDeviceStrategy

from voxeldit2 import VoxelDiT2
from voxeldit2.iso4nm.callbacks import JointLogging
from voxeldit2.iso4nm.callbacks.checkpoint import AtomicCheckpointIO
from voxeldit2.iso4nm.callbacks.tensorboard import log_panel
from voxeldit2.iso4nm.metrics import MONITOR
from voxeldit2.iso4nm.transforms import FINE
from voxeldit2.iso4nm.transforms.preview import capture_panel


def test_tensorboard_panel_preserves_rows_and_slice_orientation():
    writer = Mock()
    raw = torch.arange(64.0).view(4, 4, 4)
    x1 = raw[None, None] / 255
    panel = capture_panel(x1 + 150 / 255, FINE, (8, 4, 4), x1, x1 + 100 / 255, steps=35)
    expected = torch.cat((raw[2], raw[:, 2], raw[:, :, 2]), dim=1).byte()
    for (_, _, strip), offset in zip(panel, (0, 100, 150), strict=True):
        assert torch.equal(strip, expected + offset)
    log_panel(writer, 5, "val", "EM", panel, sample_step=5)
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


def test_train_images_reuse_main_pass_and_probes_only_use_one_crop(
    cfg, tmp_path, fit, events, monkeypatch
):
    (tmp_path / "Raw").symlink_to(tmp_path / "EM", target_is_directory=True)
    cfg["data"]["datasets"]["Raw"] = cfg["data"]["datasets"]["EM"]
    cfg["data"].update(steps_per_epoch=3, batch_size=4)
    forward = VoxelDiT2.forward
    calls = Counter()

    def count_forward(self, x, t, spacing, *, return_segmentation=False):
        if return_segmentation:
            assert torch.as_tensor(t).eq(1).all()
        calls[self.training, torch.is_grad_enabled(), len(x), return_segmentation] += 1
        return forward(self, x, t, spacing, return_segmentation=return_segmentation)

    monkeypatch.setattr(VoxelDiT2, "forward", count_forward)
    job = fit(steps=5)
    assert isinstance(job.trainer.logger, TensorBoardLogger)
    views = 1 + 8 * 2  # sanity and two validation epochs per group
    assert calls == {
        (True, True, 4, False): 4,
        (True, True, 4, True): 1,  # seed 42 draws paired EM at step 2
        (True, False, 1, True): 1,  # shift at step 2
        (True, False, 1, False): 1,  # rotation at step 4
        (False, False, 1, True): views,  # paired native input only
        (False, False, 1, False): 5 * views,
    }
    log = events()
    assert [e.step for e in log.Scalars("train/rotation_mae")] == [5]
    for head in ("reconstruction", "foreground", "medial"):
        assert [e.step for e in log.Scalars(f"train/{head}_shift_mae")] == [3]
    assert [e.step for e in log.Images("train/EM/input_above_prediction")] == [3]
    assert [e.step for e in log.Images("train/EM/instance_foreground")] == [3]
    assert [e.step for e in log.Images("train/Raw/input_above_prediction")] == [3, 5]
    assert [e.step for e in log.Images("val/EM/input_above_prediction")] == [3, 5]
    legends = log.Tensors("train/Raw/legend/text_summary")
    for event, source in zip(legends, (1, 4), strict=True):
        text = event.tensor_proto.string_val[0].decode()
        assert f"sample step {source}" in text and "Model input" in text and "one pass" in text


def test_lightning_rich_bar_keeps_redirected_stdout_plain(fit, monkeypatch, capsys):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "240")
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    # Render even the single validation batch before Lightning hides its row.
    refresh = RichProgressBar.refresh
    monkeypatch.setattr(
        RichProgressBar, "refresh", lambda self, hard=False: refresh(self, hard=True)
    )
    fit()
    log, display = capsys.readouterr()
    assert display.index("Sanity Checking") < display.index("Epoch")
    assert log.index("Sanity check: EM") < log.index("step=1/1")
    assert "Epoch" in display and "Validation" in display
    assert "loss:" in display and "native_mae:" in display and "lr:" in display
    assert "foreground_loss:" in display and "medial_loss:" in display
    assert "step=1/1" in log and "Saved " in log
    assert "mean_corrected_mae=" in log and "mean_segmentation_loss=" in log
    assert "\x1b" not in log and "Epoch" not in log


def test_bar_loss_and_mae_are_means_over_ranks(fit, monkeypatch):
    seen = []

    def reduce(self, tensor, *args, reduce_op="mean", **kwargs):
        if reduce_op == "mean" and tensor.shape == (6,):
            seen.append(tensor.clone())
            return tensor + 1  # stand in for ranks whose own values differ
        return tensor

    monkeypatch.setattr(SingleDeviceStrategy, "reduce", reduce)
    bar = fit().trainer.progress_bar_metrics
    (local,) = seen
    assert bar["loss"] == pytest.approx(local[0].item() + 1)
    assert bar["native_mae"] == pytest.approx(local[2].item() + 1)


def test_logger_can_be_disabled_without_disabling_best_selection(cfg, tmp_path, fit):
    cfg["trainer"]["logger"] = False
    job = fit()
    assert job.trainer.logger is None
    assert {p.name for p in (tmp_path / "run").iterdir()} == {
        "best.ckpt",
        "last.ckpt",
        "config.yaml",
    }


def test_interruption_flushes_probe_and_resume_runs_validation_hooks(cfg, fit, events, monkeypatch):
    cfg["trainer"].update(max_steps=7, log_every_n_steps=10)
    cfg["save_every"] = 5
    save = AtomicCheckpointIO.save_checkpoint
    sanity = []
    start = JointLogging.on_validation_batch_start

    def record(self, trainer, *args, **kwargs):
        if trainer.sanity_checking:
            sanity.append(trainer.global_step)
        return start(self, trainer, *args, **kwargs)

    def interrupt(self, state, path, **kwargs):
        save(self, state, path, **kwargs)
        if state["global_step"] == 5:
            assert [e.step for e in events().Scalars("train/rotation_mae")] == [5]
            raise RuntimeError("simulated stop")

    monkeypatch.setattr(JointLogging, "on_validation_batch_start", record)
    with monkeypatch.context() as stop:
        stop.setattr(AtomicCheckpointIO, "save_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="simulated stop"):
            fit()
    job = fit(resume=True)
    assert sanity == [0, 5]
    assert not hasattr(job.model, "on_prediction")
    log = events()
    assert [event.step for event in log.Scalars("train/rotation_mae")] == [5]
    assert [event.step for event in log.Scalars(MONITOR)] == [7]
