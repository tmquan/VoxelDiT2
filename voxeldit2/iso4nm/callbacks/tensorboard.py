"""Compact sample panels and interval summaries for Lightning."""

import sys
import time
from collections import Counter
from functools import partial

import numpy as np
import pytorch_lightning as pl
from PIL import Image, ImageDraw, ImageFont
from pytorch_lightning.loggers import TensorBoardLogger

from ..metrics import MONITOR, VALIDATION_KEYS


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


class CPTLogging(pl.Callback):
    """Report named Lightning metrics and render detached previews on rank zero."""

    def __init__(self, logger=None):
        self.logger = logger
        self.report = partial(print, file=None if sys.stdout.isatty() else sys.stdout, flush=True)
        self.train_panels = {}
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
                f"VoxelDiT2 CPT | {sum(p.numel() for p in pl_module.parameters()):,} parameters | "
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
        if trainer.sanity_checking or not trainer.is_global_zero:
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
            mae = metrics[MONITOR]
            self.report(f"{self.validation_label} mean_corrected_mae={mae:.6f}")

    def on_train_epoch_end(self, trainer, pl_module):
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
