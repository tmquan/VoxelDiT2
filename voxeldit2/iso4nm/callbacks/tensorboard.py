"""Compact sample panels and interval summaries for Lightning."""

import sys
import time
from collections import Counter
from functools import partial

import numpy as np
import pytorch_lightning as pl
import torch
from PIL import Image, ImageDraw, ImageFont
from pytorch_lightning.loggers import TensorBoardLogger

from ..metrics import MONITOR, RECONSTRUCTION_MAE, VALIDATION_KEYS
from ..metrics.artifacts import ArtifactMetrics


def log_panel(writer, step, stage, name, rows, *, sample_step):
    """Keep the labels outside the data so no EM pixels are hidden."""
    side = max(180, rows[0][2].size(0))
    pad, gap, header = side // 18, side // 90, side // 4
    font = ImageFont.load_default(size=side // 14)
    small = ImageFont.load_default(size=side // 19)
    image = Image.new("RGB", (4 * side, header + len(rows) * (side + gap)), "#101721")
    draw = ImageDraw.Draw(image)
    title = f"{stage.upper()} / {name}"
    timing = f"Sample {sample_step:,}  /  End {step:,}" if stage == "train" else f"Step {step:,}"
    draw.text((pad, header // 3), title, "#f2f6fc", font, anchor="lm")
    draw.text((pad, 2 * header // 3), timing, "#b4c4d8", small, anchor="lm")
    for col, axis in enumerate(("XY", "XZ", "YZ")):
        draw.text(((col + 1.5) * side, header // 2), axis, "#f2f6fc", font, anchor="mm")
    for index, (label, detail, strip) in enumerate(rows):
        top = header + index * (side + gap)
        color = "#62e2c3" if label == "Denoised output" else "#b7d8ff"
        draw.text((pad, top + side * 0.45), label, color, font, anchor="lm")
        draw.text((pad, top + side * 0.55), detail, "#b4c4d8", small, anchor="lm")
        pixels = Image.fromarray(strip.numpy())
        if pixels.height != side:
            pixels = pixels.resize((3 * side, side), Image.Resampling.NEAREST)
        image.paste(pixels, (side, top))

    prefix = f"{stage}/{name}"
    writer.add_image(f"{prefix}/input_above_prediction", np.asarray(image), step, dataformats="HWC")
    legend = "\n".join(
        f"{i}. **{label}**: {detail}" for i, (label, detail, _) in enumerate(rows, 1)
    )
    explanation = (
        "The model sees x(t), not x1 unless t = 1. The output is its single clean estimate "
        "before the optimizer update. Axes reflect training augmentation. A synthetic gap "
        "hides only the indicated input section (zero-based); its target is retained."
        if stage == "train"
        else "The model starts at x1. The denoised output is corrected once using only the "
        "degraded measurements. The measured EM is the scoring target, not a correction input."
    )
    writer.add_text(
        f"{prefix}/legend",
        f"**{title}** · sample step {sample_step:,} · epoch end {step:,}  \n"
        "Columns: XY (fixed Z), XZ (fixed Y), YZ (fixed X). Spacing is ZYX.\n\n"
        f"{legend}\n\n{explanation}\n\n"
        "Measured EM uses its native spacing. Coarser cells are repeated for display on the 4 nm grid. "
        "In Valid targets, black means a defect or a black measured voxel. Synthetic input gaps remain supervised.",
        step,
    )


def log_segmentation(writer, step, stage, name, panel, *, sample_step):
    """Show the fine output, its actual loss-grid mean and the corresponding native label."""
    spacing, em, strips = panel
    side = max(180, em.size(0))
    pad, gap, header = side // 16, side // 48, side // 3
    left = side // 5
    width = left + 4 * (side + gap)
    height = header + 3 * (side + gap)
    font = ImageFont.load_default(size=side // 15)
    small = ImageFont.load_default(size=side // 20)
    pitch = " x ".join(f"{v:g}" for v in spacing)
    prefix = f"{stage}/{name}"
    columns = ("Measured EM", "4 nm prediction", "Native mean", "Native target")
    excluded = (240, 88, 139)
    for (key, title, colors), maps in zip(
        (
            ("instance_foreground", "Instance foreground", [(0, 0, 0), (255, 255, 255)]),
            (
                "soft_distance_to_boundary",
                "Soft distance to boundary",
                [(5, 13, 26), (55, 84, 169), (38, 187, 178), (255, 238, 133)],
            ),
        ),
        strips,
        strict=True,
    ):
        stops = np.linspace(0, 255, len(colors))
        palette = np.stack(
            [np.interp(np.arange(256), stops, c) for c in zip(*colors, strict=True)], axis=1
        ).astype("u1")
        image = Image.new("RGB", (width, height), "#101721")
        draw = ImageDraw.Draw(image)
        draw.text((pad, pad), f"{stage.upper()} / {name}   {title}", "#f2f6fc", font, anchor="lm")
        draw.text(
            (pad, 2 * pad),
            f"Step {sample_step:,}   |   Native ZYX: {pitch} nm",
            "#b4c4d8",
            small,
            anchor="lm",
        )
        bar = Image.fromarray(palette[None]).resize((side, side // 26))
        image.paste(bar, (width - side - 2 * pad, pad - bar.height // 2))
        draw.text((width - side - 3 * pad, pad), "0", "#f2f6fc", small, anchor="lm")
        draw.text((width - pad, pad), "1", "#f2f6fc", small, anchor="rm")
        draw.text((width - pad, 2 * pad), "Pink = excluded from loss", excluded, small, anchor="rm")
        for col, label in enumerate(columns):
            x = left + col * (side + gap)
            draw.text((x + side // 2, header - pad), label, "#d6e6fd", small, anchor="mm")
        fine, native, target, mask = maps.numpy()
        truth = palette[target]
        truth[mask == 0] = excluded
        for col, strip in enumerate((em.numpy(), palette[fine], palette[native], truth)):
            for row, pixels in enumerate(np.split(strip, 3, axis=1)):
                y = header + row * (side + gap)
                if col == 0:
                    axis = ("XY", "XZ", "YZ")[row]
                    draw.text((left // 2, y + side // 2), axis, "#b7d8ff", small, anchor="mm")
                tile = Image.fromarray(pixels)
                if tile.height != side:
                    tile = tile.resize((side, side), Image.Resampling.NEAREST)
                image.paste(tile, (left + col * (side + gap), y))
        writer.add_image(f"{prefix}/{key}", np.asarray(image), step, dataformats="HWC")
    writer.add_text(
        f"{prefix}/segmentation_legend",
        f"Sample step {sample_step:,} · Native ZYX {pitch} nm. Rows: XY, XZ, YZ. "
        "Measured EM is the reference; predictions use t=1. Native mean averages the 4 nm "
        "scores over each fully covered acquisition voxel before loss. Pink targets are ignored. "
        "Instance foreground is one (white) inside an instance and zero (black) on its "
        "boundary and on background. Soft distance is zero wherever the foreground is zero "
        "and one along the center line of each instance.",
        step,
    )


def _shared_panel(trainer, panel):
    """The first labeled view can belong to a nonzero rank, e.g. CREMI C after C+."""
    if trainer.world_size == 1:
        return panel
    candidate = trainer.global_rank if panel is not None else trainer.world_size
    rank = torch.tensor(candidate, device=trainer.strategy.root_device)
    owner = trainer.strategy.reduce(rank, reduce_op="min").item()
    if owner == trainer.world_size:
        return None
    if owner == 0:
        return panel
    return trainer.strategy.broadcast(panel if trainer.global_rank == owner else None, src=owner)


class JointLogging(pl.Callback):
    """Report named Lightning metrics and render detached previews on rank zero."""

    def __init__(self, logger=None):
        self.logger = logger
        self.report = partial(print, file=None if sys.stdout.isatty() else sys.stdout, flush=True)
        self.train_panels = {}
        self.train_segmentation = {}
        self.sums = {}

    def on_train_start(self, trainer, pl_module):
        self.first = trainer.global_step + 1
        self.clock = time.monotonic()
        self.counts = Counter()
        self.sums.clear()
        if trainer.is_global_zero:
            if trainer.ckpt_path:
                self.report(f"Resuming {trainer.ckpt_path} at step {trainer.global_step}")
            self.report(
                f"VoxelDiT2 joint | {sum(p.numel() for p in pl_module.parameters()):,} parameters | "
                f"{pl_module.hparams.crop}³ | {trainer.world_size} ranks × "
                f"{trainer.datamodule.hparams.batch_size} crops | {trainer.default_root_dir}"
            )

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        # Attaching earlier creates events even if sanity or checkpoint restoration fails.
        if trainer.global_step + 1 != self.first or trainer.loggers or self.logger is False:
            return
        if self.logger is None or self.logger is True:
            trainer.logger = TensorBoardLogger(
                trainer.default_root_dir,
                name="",
                version="",
                default_hp_metric=False,
                purge_step=self.first if trainer.ckpt_path else None,
            )
        else:
            trainer.loggers = self.logger if isinstance(self.logger, list) else [self.logger]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if outputs["seg_preview"] is not None:
            self.train_segmentation[batch.name] = trainer.global_step, outputs["seg_preview"]
        if not trainer.is_global_zero:
            return
        step = trainer.global_step
        if outputs["preview"] is not None:
            self.train_panels[batch.name] = step, outputs["preview"]
        metrics = trainer.callback_metrics
        for key in outputs["metrics"]:
            self.sums[key] = self.sums.get(key, 0) + metrics[key]
            self.counts[key] += 1
        self.lr = metrics["train/lr"]
        if (
            step == self.first
            or step % trainer.log_every_n_steps == 0
            or trainer.is_last_batch
            or step == trainer.max_steps
        ):
            self._flush(trainer)

    def _flush(self, trainer):
        if not self.sums:
            return
        row = {key: float(total / self.counts[key]) for key, total in self.sums.items()}
        row["train/lr"] = float(self.lr)
        for logger in trainer.loggers:
            logger.log_metrics(row, step=trainer.global_step)
            logger.save()
        elapsed = (time.monotonic() - self.clock) / self.counts["train/loss"]
        self.report(
            f"step={trainer.global_step}/{trainer.max_steps} loss={row['train/loss']:.6f} "
            f"native_mae={row['train/native_mae']:.5f} lr={self.lr:.3g} {elapsed:.2f}s/step"
        )
        self.clock = time.monotonic()
        self.sums.clear()
        self.counts.clear()

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        # Commit the current window, including sparse probes, before publishing any full save.
        if trainer.is_global_zero:
            self._flush(trainer)

    def on_train_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            self._flush(trainer)

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        if not trainer.is_global_zero:
            return
        steps = pl_module.hparams.val_diffusion_steps
        sampler = f"{steps} Euler step{'s' if steps != 1 else ''} + correction"
        if pl_module.val_origins == 4:
            sampler += ", four origins"
        if pl_module.smooth_correction:
            sampler += ", three smooth updates"
        if trainer.sanity_checking:
            self.report(f"Sanity check: {batch[0]}, {sampler}")
            return
        if batch_idx == 0:
            self.validation_label = (
                f"step={trainer.global_step}"
                if trainer.state.fn == "fit"
                else f"checkpoint={trainer.ckpt_path}"
            )
            self.report(f"{self.validation_label} validation: {sampler}")

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if trainer.sanity_checking:
            return
        self._log_segmentation(trainer, "val", batch[0], outputs["seg_preview"])
        if not trainer.is_global_zero:
            return
        for logger in trainer.loggers:
            if isinstance(logger, TensorBoardLogger) and outputs["preview"] is not None:
                log_panel(
                    logger.experiment,
                    trainer.global_step,
                    "val",
                    batch[0],
                    outputs["preview"],
                    sample_step=trainer.global_step,
                )

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking and trainer.is_global_zero:
            metrics = trainer.callback_metrics
            for name, *_ in trainer.datamodule.val_set.groups:
                prefix = f"val/{name}/"
                if prefix + "corrected/mae" in metrics:
                    values = " ".join(f"{k}={metrics[prefix + k]:.4f}" for k in VALIDATION_KEYS)
                    self.report(f"{self.validation_label} {name} native {values}")
                    if pl_module.artifact_metrics:
                        values = " ".join(
                            f"{k}={metrics[prefix + k]:.6f}"
                            for k in ArtifactMetrics.keys
                            if prefix + k in metrics
                        )
                        self.report(f"{self.validation_label} {name} artifacts {values}")
            mae = metrics[RECONSTRUCTION_MAE]
            self.report(f"{self.validation_label} mean_corrected_mae={mae:.6f}")
            self.report(
                f"{self.validation_label} mean_segmentation_loss={metrics[MONITOR]:.6f} "
                f"foreground_dice={metrics['val/foreground_dice']:.5f} "
                f"medial_mae={metrics['val/medial_mae']:.5f}"
            )

    def _log_segmentation(self, trainer, stage, name, local):
        loggers = [logger for logger in trainer.loggers if isinstance(logger, TensorBoardLogger)]
        if not loggers:
            return
        panel = _shared_panel(trainer, local)
        if not trainer.is_global_zero or panel is None:
            return
        sample_step = trainer.global_step
        if stage == "train":
            sample_step, panel = panel
        for logger in loggers:
            log_segmentation(
                logger.experiment, trainer.global_step, stage, name, panel, sample_step=sample_step
            )

    def on_train_epoch_end(self, trainer, pl_module):
        for name, *_ in trainer.datamodule.train_set.groups:
            self._log_segmentation(trainer, "train", name, self.train_segmentation.get(name))
        self.train_segmentation.clear()
        if not trainer.is_global_zero:
            return
        for logger in trainer.loggers:
            if not isinstance(logger, TensorBoardLogger):
                continue
            for name, (sample_step, panel) in self.train_panels.items():
                log_panel(
                    logger.experiment,
                    trainer.global_step,
                    "train",
                    name,
                    panel,
                    sample_step=sample_step,
                )
            logger.save()
        self.train_panels.clear()
