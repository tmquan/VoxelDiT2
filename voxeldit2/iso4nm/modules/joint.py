"""Joint 4 nm training with native-grid supervision and Lightning automatic optimization."""

import math

import pytorch_lightning as pl
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from ..callbacks import JointLogging
from ..callbacks.checkpoint import BestCheckpoint, CheckpointIntegrity
from ..losses import SegmentationStats, flow_loss, segmentation_loss
from ..metrics import MONITOR, RECONSTRUCTION_MAE, VALIDATION_KEYS, evaluate_view
from ..metrics.artifacts import ArtifactMetrics
from ..models import VoxelDiT2, validate_crop
from ..transforms import target_validity
from ..transforms.preview import capture_panel, capture_segmentation
from ..transforms.shifts import random_shift

PRECISIONS = ("32-true", "bf16-mixed")


def lr_factor(step, warmup, schedule_steps):
    """One-based warmup/cosine multiplier; extensions hold the original final rate."""
    step = min(step, schedule_steps)
    progress = max(0, step - warmup) / max(1, schedule_steps - warmup)
    warm = min(1.0, step / max(1, warmup))
    return warm * (0.55 + 0.45 * math.cos(math.pi * progress))


class VoxelDiT2Module(pl.LightningModule):
    def __init__(
        self,
        crop: int = 480,
        patch: int = 16,
        patch_halo: int = 2,
        spatial_refinement: bool = True,
        width: int = 2560,
        depth: int = 32,
        heads: int = 16,
        ar: bool = True,
        checkpointing: bool = True,
        seed: int = 42,
        lr: float = 1e-5,
        warmup: int = 500,
        section_dropout: float = 0.1,
        mse_weight: float = 1.0,
        mae_weight: float = 1.0,
        reconstruction_seam_weight: float = 0.2,
        foreground_weight: float = 1.0,
        medial_weight: float = 1.0,
        foreground_seam_weight: float = 0.2,
        medial_seam_weight: float = 0.2,
        rotation_every: int = 4,
        rotation_weight: float = 0.1,
        shift_every: int = 4,
        reconstruction_shift_weight: float = 0.1,
        foreground_shift_weight: float = 0.05,
        medial_shift_weight: float = 0.05,
        val_diffusion_steps: int = 1,
    ):
        super().__init__()
        validate_crop(crop, patch, ar)
        if not math.isfinite(lr) or lr <= 0 or warmup < 0 or seed < 0:
            raise ValueError("Expected positive finite lr and nonnegative warmup and seed")
        if not 0 <= section_dropout <= 1:
            raise ValueError("section_dropout must be a probability in [0, 1]")
        for interval in (rotation_every, shift_every, val_diffusion_steps):
            if type(interval) is not int or interval < 1:
                raise ValueError("Probe intervals and validation steps must be positive integers")
        self.save_hyperparameters(logger=False)
        for name, value in self.hparams.items():
            if name.endswith("_weight") and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        self.shift_weights = (
            reconstruction_shift_weight,
            foreground_shift_weight,
            medial_shift_weight,
        )
        if any(self.shift_weights) and patch < 2:
            raise ValueError("Sub-patch shifts require a stride of at least two")
        self.model = VoxelDiT2(
            patch,
            width,
            depth,
            heads,
            ar,
            patch_halo=patch_halo,
            spatial_refinement=spatial_refinement,
        )
        self.schedule_steps = None
        self._previewed = set()
        self._seg_previewed = set()
        self.val_origins = 1
        self.smooth_correction = False
        self.artifact_metrics = False

    def forward(self, x, t, spacing, *, return_segmentation=False):
        return self.model(x, t, spacing, return_segmentation=return_segmentation)

    def configure_callbacks(self):
        return [CheckpointIntegrity()]

    def scheduled_lr(self, step):
        return self.hparams.lr * lr_factor(step, self.hparams.warmup, self.schedule_steps)

    def setup(self, stage):
        if self.trainer.precision not in PRECISIONS:
            raise ValueError(f"Supported precisions: {PRECISIONS}")
        if stage == "fit" and self.trainer.accumulate_grad_batches != 1:
            raise ValueError("Joint training requires one optimizer step per batch")
        # A plain Trainer logs sampled steps; the CLI reports window means instead.
        self._interval_logging = any(isinstance(cb, JointLogging) for cb in self.trainer.callbacks)

    def configure_model(self):
        if self.hparams.checkpointing:
            self.model.enable_gradient_checkpointing()

    def on_fit_start(self):
        if self.device.type == "cuda":
            # Compiled blocks can select a different graph on replay across the three grids.
            if not self.hparams.checkpointing:
                for block in self.model.patch_blocks:
                    block.compile()
            if self.model.patch_halo or self.model.refiner is not None:
                self.model.fine_readout = torch.compile(self.model.fine_readout, dynamic=False)

    def configure_optimizers(self):
        hp = self.hparams
        # Lightning's mixed-precision plugin cannot clip gradients with fused AdamW.
        fused = self.device.type == "cuda" and self.trainer.precision == "32-true"
        optimizer = AdamW(self.parameters(), lr=hp.lr, betas=(0.9, 0.99), fused=fused)
        if self.schedule_steps is None:
            self.schedule_steps = self.trainer.max_steps
            if self.schedule_steps < 1:
                self.schedule_steps = self.trainer.estimated_stepping_batches
        scheduler = LambdaLR(optimizer, lambda n: lr_factor(n + 1, hp.warmup, self.schedule_steps))
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_before_optimizer_step(self, optimizer):
        # Fail on nonfinite gradients even when Trainer has clipping disabled.
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True)

    def on_train_epoch_start(self):
        self._previewed.clear()
        self._seg_previewed.clear()

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # Let Lightning run validation even when max_steps ends a partial interval.
        if self.global_step == self.trainer.max_steps:
            self.trainer.should_stop = True

    def _segmentation(self, crop, fields, valid, *, preview, probabilities=False, artifacts=None):
        panel = None
        show = (
            preview and self._interval_logging and not self.trainer.sanity_checking and self.logger
        )

        def capture(fine, native, target, keep):
            nonlocal panel
            if artifacts is not None:
                artifacts.boundary(native, target, keep)
            if show:
                panel = capture_segmentation(crop.raw, crop.spacing, fine, native, target, keep)

        stats = segmentation_loss(
            fields,
            crop.targets,
            crop.spacing,
            valid,
            patch=self.hparams.patch,
            on_prediction=capture if show or artifacts is not None else None,
            probabilities=probabilities,
        )
        return stats, panel

    def _joint_loss(self, reconstruction, local):
        totals = self.trainer.strategy.reduce(local.detached(), reduce_op="sum")
        global_stats = SegmentationStats(*totals)
        # DDP averages gradients over all ranks, including those with no annotations.
        scale = self.trainer.world_size / global_stats.counts.clamp_min(1)
        foreground, medial = local.losses * scale
        foreground_seam, medial_seam = local.seams * scale
        hp = self.hparams
        loss = (
            reconstruction
            + hp.foreground_weight * foreground
            + hp.medial_weight * medial
            + hp.foreground_seam_weight * foreground_seam
            + hp.medial_seam_weight * medial_seam
        )
        return loss, global_stats.metrics("train")

    def _shift_loss(self, local):
        # Only the first crop is probed. Its support can differ from the full batch's.
        totals, counts = self.trainer.strategy.reduce(local.detach().clone(), reduce_op="sum")
        scaled = local[0] * (self.trainer.world_size / counts.clamp_min(1))
        names = ("reconstruction", "foreground", "medial")
        metrics = {
            f"train/{name}_shift_mae": totals[i] / count
            for i, (name, count) in enumerate(zip(names, counts.tolist(), strict=True))
            if self.shift_weights[i] and count
        }
        return sum(w * term for w, term in zip(self.shift_weights, scaled, strict=True)), metrics

    def training_step(self, batch, batch_idx):
        hp, step = self.hparams, self.global_step + 1
        supervised = target_validity(batch.raw, batch.valid)
        preview = seg_preview = None

        def capture(x1, state, pred, t, dropped):
            nonlocal preview
            preview = capture_panel(
                batch.raw,
                batch.spacing,
                batch.observed,
                x1,
                pred,
                state=state,
                t=t,
                valid=supervised,
                dropped=dropped[0].item(),
                section_axis=batch.section_axes[0],
            )
            self._previewed.add(batch.name)

        want_preview = (
            self._interval_logging
            and self.trainer.is_global_zero
            and self.logger
            and batch.name not in self._previewed
        )
        probe, remainder = divmod(step, hp.rotation_every)
        weight = hp.rotation_weight if remainder == 0 else 0
        seed = hp.seed + self.global_step * self.trainer.world_size + self.global_rank
        shift = shift_support = None
        if any(self.shift_weights) and (step - 2) % hp.shift_every == 0:
            shift = random_shift(hp.patch, seed)
            if batch.targets is not None and any(self.shift_weights[1:]):
                shift_support = batch.targets[:1] >= 0
        result = flow_loss(
            self.model,
            batch.raw,
            batch.spacing,
            batch.observed,
            hp.crop,
            hp.patch,
            seed,
            valid=batch.valid,
            section_axes=batch.section_axes,
            section_dropout=hp.section_dropout,
            mse_weight=hp.mse_weight,
            mae_weight=hp.mae_weight,
            seam_weight=hp.reconstruction_seam_weight,
            rotation_weight=weight,
            rotation_plane=probe - 1,
            shift=shift,
            shift_support=shift_support,
            on_prediction=capture if want_preview else None,
            return_segmentation=batch.targets is not None,
        )
        if batch.targets is not None:
            result, logits = result
            local, seg_preview = self._segmentation(
                batch, logits, supervised, preview=batch.name not in self._seg_previewed
            )
            if seg_preview is not None:
                self._seg_previewed.add(batch.name)
        else:
            local = SegmentationStats.unpaired(self.model.segmentation_heads)
        reconstruction, mae, seam, rotation, dropped, *probes = result
        loss, metrics = self._joint_loss(reconstruction, local)
        if probes:
            shift_loss, shift_metrics = self._shift_loss(probes[0])
            loss = loss + shift_loss
            metrics.update(shift_metrics)

        # Only local terms need averaging. Supported head/probe means already span all ranks.
        terms = {
            "train/loss": loss.detach(),
            "train/reconstruction_loss": reconstruction.detach(),
            "train/native_mae": mae,
            "train/seam": seam,
            "train/section_dropout_fraction": dropped,
            "train/invalid_fraction": (~supervised).float().mean(),
        }
        if weight:
            terms["train/rotation_mae"] = rotation
        means = self.trainer.strategy.reduce(
            torch.stack(tuple(terms.values())).float(), reduce_op="mean"
        )
        if not torch.isfinite(means).all():
            raise FloatingPointError(f"Non-finite loss or metric at step {step}")
        metrics.update(zip(terms, means, strict=True))
        lr = self.optimizers(use_pl_optimizer=False).param_groups[0]["lr"]
        metrics["train/lr"] = lr
        bar = {
            "step": step,
            "loss": metrics["train/loss"],
            "native_mae": metrics["train/native_mae"],
        }
        for head in ("foreground", "medial"):
            if f"train/{head}_loss" in metrics:
                bar[f"{head}_loss"] = metrics[f"train/{head}_loss"]
        bar["lr"] = lr
        self.log_dict(
            bar,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            logger=False,
            batch_size=len(batch.raw),
        )
        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=False,
            logger=bool(self.logger) and not self._interval_logging,
            batch_size=len(batch.raw),
        )
        return {"loss": loss, "metrics": metrics, "preview": preview, "seg_preview": seg_preview}

    def on_validation_epoch_start(self):
        self._val_segmentation = torch.zeros(len(SegmentationStats._fields), 2, device=self.device)

    def validation_step(self, batch, batch_idx):
        """Each rank contributes its own views, including an empty shard when needed."""
        name, count, views = batch
        scores = torch.zeros(len(VALIDATION_KEYS), device=self.device)
        artifacts = (
            ArtifactMetrics(self.hparams.patch, self.device) if self.artifact_metrics else None
        )
        segmentation = torch.zeros_like(self._val_segmentation)
        steps = self.hparams.val_diffusion_steps
        preview = seg_preview = None
        for view, crop in views:
            result = evaluate_view(
                self.model,
                crop.raw,
                crop.spacing,
                crop.observed,
                crop.valid,
                side=self.hparams.crop,
                steps=steps,
                view=view,
                return_segmentation=crop.targets is not None,
                origins=self.val_origins,
                smooth_correction=self.smooth_correction,
                artifacts=artifacts,
                targets=crop.targets,
            )
            if crop.targets is not None:
                result, fields = result
                stats, panel = self._segmentation(
                    crop,
                    fields,
                    target_validity(crop.raw, crop.valid),
                    preview=seg_preview is None,
                    probabilities=self.val_origins == 4,
                    artifacts=artifacts,
                )
                if panel is not None:
                    seg_preview = panel
                segmentation += stats.detached()
                del fields
            metrics, x1, corrected = result
            scores += torch.stack([metrics[k] for k in VALIDATION_KEYS])
            if view == 0 and not self.trainer.sanity_checking and self.logger:
                preview = capture_panel(
                    crop.raw,
                    crop.spacing,
                    crop.observed,
                    x1,
                    corrected,
                    steps=steps,
                    valid=target_validity(crop.raw, crop.valid),
                )
            del result, x1, corrected

        # Every rank participates, including ranks without a local labeled view.
        totals = self.trainer.strategy.reduce(segmentation, reduce_op="sum")
        self._val_segmentation += totals
        scores = self.trainer.strategy.reduce(scores, reduce_op="sum") / count
        finite = torch.isfinite(scores).all() & torch.isfinite(totals).all()
        if artifacts is not None:
            diagnostics = self.trainer.strategy.reduce(artifacts.totals, reduce_op="sum")
            finite &= torch.isfinite(diagnostics).all()
        if not finite:
            raise FloatingPointError(
                f"Non-finite validation metrics for {name} at step {self.global_step}"
            )
        if self.trainer.sanity_checking:
            return None
        scores = dict(zip(VALIDATION_KEYS, scores, strict=True))
        if artifacts is not None:
            scores.update(artifacts.means(diagnostics))
        metrics = {f"val/{name}/{key}": value for key, value in scores.items()}
        metrics[RECONSTRUCTION_MAE] = scores["corrected/mae"]
        metrics.update(SegmentationStats(*totals).metrics(f"val/{name}"))
        if self.logger:
            metrics["step"] = self.global_step
        self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=1, logger=bool(self.logger))
        return {"preview": preview, "seg_preview": seg_preview}

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        stats = SegmentationStats(*self._val_segmentation)
        if not stats.counts.all():
            raise ValueError("Validation requires supported foreground and medial targets")
        metrics = stats.metrics("val")
        metrics[MONITOR] = (stats.losses / stats.counts).mean()
        self.log_dict(metrics, on_epoch=True, logger=bool(self.logger))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["schedule_steps"] = self.schedule_steps
        # Weights-only best files omit callback state. A best may be newer than last.
        if "optimizer_states" not in checkpoint:
            for callback in self.trainer.checkpoint_callbacks:
                if isinstance(callback, BestCheckpoint):
                    checkpoint["best_checkpoint"] = callback.state_dict()
                    break

    def on_load_checkpoint(self, checkpoint):
        saved = checkpoint.get("hyper_parameters")
        if not isinstance(saved, dict) or saved.keys() != self.hparams.keys():
            raise ValueError("Expected the current joint checkpoint hyperparameters")
        for key, value in self.hparams.items():
            if saved[key] != value:
                raise ValueError(f"Resume config changed: {key}={saved[key]}")
        self.schedule_steps = checkpoint.get("schedule_steps")
        if type(self.schedule_steps) is not int or self.schedule_steps < 1:
            raise ValueError("Invalid learning-rate schedule horizon")
