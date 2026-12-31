"""Voxel-space reconstruction and joint fine-tuning with Lightning automatic optimization."""

import math

import pytorch_lightning as pl
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from ..callbacks import CPTLogging
from ..callbacks.checkpoint import BestCheckpoint, CheckpointIntegrity
from ..losses import SegmentationStats, flow_loss, segmentation_loss
from ..metrics import MONITOR, SFT_MONITOR, VALIDATION_KEYS, evaluate_view
from ..models import VoxelDiT2, load_cpt, load_pixeldit2, validate_crop
from ..transforms import target_validity
from ..transforms.preview import capture_panel, capture_segmentation

PRECISIONS = ("32-true", "bf16-mixed")


def lr_factor(step, warmup, schedule_steps):
    """One-based warmup/cosine multiplier; extensions hold the original final rate."""
    step = min(step, schedule_steps)
    progress = max(0, step - warmup) / max(1, schedule_steps - warmup)
    warm = min(1.0, step / max(1, warmup))
    return warm * (0.55 + 0.45 * math.cos(math.pi * progress))


# The reconstruction loss used these constants before they became options.
LEGACY_WEIGHTS = {"mse_weight": 1.0, "mae_weight": 0.1, "reconstruction_seam_weight": 0.05}
# Joint checkpoints saved before these options had no seam terms and no head warmup.
LEGACY_SEGMENTATION = {
    "foreground_seam_weight": 0.0,
    "medial_seam_weight": 0.0,
    "segmentation_warmup": 0,
}
# Earlier names of today's options. One weight used to cover the seams of both heads.
RENAMED = {
    "seam_weight": ("reconstruction_seam_weight",),
    "segmentation_seam_weight": ("foreground_seam_weight", "medial_seam_weight"),
}

class VoxelDiT2CPTModule(pl.LightningModule):
    def __init__(
        self,
        init: str | None,
        crop: int = 480,
        patch: int = 16,
        width: int = 1280,
        depth: int = 32,
        heads: int = 16,
        ar: bool = True,
        checkpointing: bool = False,
        seed: int = 42,
        lr: float = 5e-5,
        warmup: int = 1000,
        section_dropout: float = 0.1,
        mse_weight: float = 1.0,
        mae_weight: float = 0.1,
        reconstruction_seam_weight: float = 0.05,
        rotation_every: int = 4,
        rotation_weight: float = 0.01,
        val_diffusion_steps: int = 1,
        segmentation: bool = False,
        foreground_weight: float = 0.002,
        medial_weight: float = 0.005,
        foreground_seam_weight: float = 0.0,
        medial_seam_weight: float = 0.0,
        segmentation_warmup: int = 0,
    ):
        super().__init__()
        validate_crop(crop, patch, ar)
        if init is not None and init.strip().lower() in ("", "false", "true", "''", '""'):
            raise ValueError("Use a local initializer or explicitly set --model.init=null")
        if not math.isfinite(lr) or lr <= 0 or warmup < 0 or seed < 0:
            raise ValueError("Expected positive finite lr and nonnegative warmup and seed")
        if not 0 <= section_dropout <= 1:
            raise ValueError("section_dropout must be a probability in [0, 1]")
        weights = (mse_weight, mae_weight, reconstruction_seam_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Reconstruction weights must be finite and nonnegative")
        if not math.isfinite(rotation_weight) or rotation_weight < 0:
            raise ValueError("rotation_weight must be finite and nonnegative")
        if rotation_every < 1 or val_diffusion_steps < 1:
            raise ValueError("rotation_every and val_diffusion_steps must be positive")
        weights = (foreground_weight, medial_weight, foreground_seam_weight, medial_seam_weight)
        if any(not math.isfinite(w) or w < 0 for w in weights) or segmentation_warmup < 0:
            raise ValueError("Segmentation weights and warmup must be finite and nonnegative")
        # Keep the exact saved hyperparameter contract for reconstruction-only checkpoints.
        joint = ("segmentation", "foreground_weight", "medial_weight", *LEGACY_SEGMENTATION)
        ignore = [] if segmentation else list(joint)
        self.save_hyperparameters(ignore=ignore, logger=False)
        self.model = VoxelDiT2(patch, width, depth, heads, ar, checkpointing, segmentation)
        self.schedule_steps = None
        self._initialized = False
        self._previewed = set()
        self._seg_previewed = set()

    def saved_hparams(self, saved):
        """Read hyperparameters saved under earlier names or before they were options."""
        saved = dict(saved or {})
        for old, names in RENAMED.items():
            if old in saved:
                value = saved.pop(old)
                saved.update({name: saved.get(name, value) for name in names})
        legacy = LEGACY_SEGMENTATION if saved.get("segmentation", False) else {}
        return {**LEGACY_WEIGHTS, **legacy, **saved}

    def forward(self, x, t, spacing, *, return_segmentation=False):
        return self.model(x, t, spacing, return_segmentation=return_segmentation)

    def configure_callbacks(self):
        return [CheckpointIntegrity()]

    def scheduled_lr(self, step):
        return self.hparams.lr * lr_factor(step, self.hparams.warmup, self.schedule_steps)

    def setup(self, stage):
        if self.trainer.precision not in PRECISIONS:
            raise ValueError(f"CPT supports only {PRECISIONS}")
        if stage == "fit" and self.trainer.accumulate_grad_batches != 1:
            raise ValueError("CPT requires one optimizer step per batch")
        if self.trainer.datamodule is not None:
            self.check_supervision(self.trainer.datamodule)
        # A plain Trainer logs each sampled step; the CLI reports window means instead.
        self._interval_logging = any(isinstance(cb, CPTLogging) for cb in self.trainer.callbacks)

    def check_supervision(self, data):
        if bool(self.model.segmentation_heads) != bool(data.hparams.get("label_pairs")):
            raise ValueError("Enable model.segmentation and supply data.label_pairs together")

    def initialize_weights(self):
        if self.hparams.init is None:
            return "scratch"
        loader = load_cpt if self.model.segmentation_heads else load_pixeldit2
        return loader(self.model, self.hparams.init)

    def on_fit_start(self):
        if not self._initialized and not self.trainer.ckpt_path:
            self.print(f"Initialization: {self.initialize_weights()}", flush=True)
            self._initialized = True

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

    def _segmentation(self, crop, logits, valid, *, preview):
        panel = None

        def capture(fine, native, target, keep):
            nonlocal panel
            panel = capture_segmentation(crop.raw, crop.spacing, fine, native, target, keep)

        show = (
            preview and self._interval_logging and not self.trainer.sanity_checking and self.logger
        )
        stats = segmentation_loss(
            logits,
            crop.targets,
            crop.spacing,
            valid,
            patch=self.hparams.patch,
            on_prediction=capture if show else None,
        )
        return stats, panel

    def _joint_loss(self, reconstruction, local):
        totals = self.trainer.strategy.reduce(local.detached(), reduce_op="sum")
        global_stats = SegmentationStats(*totals)
        # DDP averages gradients over all ranks, including those with no annotations.
        scale = self.trainer.world_size / global_stats.counts.clamp_min(1)
        foreground, medial = local.losses * scale
        foreground_seam, medial_seam = local.seams * scale
        loss = (
            reconstruction
            + self.hparams.foreground_weight * foreground
            + self.hparams.medial_weight * medial
            + self.hparams.foreground_seam_weight * foreground_seam
            + self.hparams.medial_seam_weight * medial_seam
        )
        metrics = global_stats.metrics("train")
        metrics["train/reconstruction_loss"] = reconstruction.detach()
        return loss, metrics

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
        if self.model.segmentation_heads:
            # New heads first fit the pretrained features; only then may they reshape them.
            self.model.detach_heads = step <= hp.segmentation_warmup
        probe, remainder = divmod(step, hp.rotation_every)
        weight = hp.rotation_weight if remainder == 0 else 0
        result = flow_loss(
            self.model,
            batch.raw,
            batch.spacing,
            batch.observed,
            hp.crop,
            hp.patch,
            hp.seed + self.global_step * self.trainer.world_size + self.global_rank,
            valid=batch.valid,
            section_axes=batch.section_axes,
            section_dropout=hp.section_dropout,
            mse_weight=hp.mse_weight,
            mae_weight=hp.mae_weight,
            seam_weight=hp.reconstruction_seam_weight,
            rotation_weight=weight,
            rotation_plane=probe - 1,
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
        elif self.model.segmentation_heads:
            local = SegmentationStats.unpaired(self.model.segmentation_heads)
        loss, mae, seam, rotation, dropped = result
        metrics = {}
        if self.model.segmentation_heads:
            loss, metrics = self._joint_loss(loss, local)
        ok = self.trainer.strategy.reduce(torch.isfinite(loss.detach()).int(), reduce_op="min")
        if not ok.item():
            raise FloatingPointError(f"Non-finite loss at step {step}")
        lr = self.optimizers(use_pl_optimizer=False).param_groups[0]["lr"]
        # A rank's own loss has no segmentation term on an unlabeled crop and a rescaled
        # one otherwise. Its mean over ranks is the weighted sum of the all-rank terms.
        shown = torch.stack((loss.detach().float(), mae.float()))
        shown = self.trainer.strategy.reduce(shown, reduce_op="mean")
        bar = {"step": step, "loss": shown[0], "native_mae": shown[1]}
        # All-rank means over supported crops. The bar keeps the previous value on
        # a step where no rank drew a labeled crop.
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
        metrics.update(
            {
                "train/loss": loss.detach(),
                "train/native_mae": mae,
                "train/seam": seam,
                "train/section_dropout_fraction": dropped,
                "train/invalid_fraction": (~supervised).float().mean(),
                "train/lr": lr,
            }
        )
        if weight:
            metrics["train/rotation_mae"] = rotation
        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=False,
            logger=bool(self.logger) and not self._interval_logging,
            sync_dist=True,
            batch_size=len(batch.raw),
        )
        return {"loss": loss, "metrics": metrics, "preview": preview, "seg_preview": seg_preview}

    def on_validation_epoch_start(self):
        if self.model.segmentation_heads:
            fields = len(SegmentationStats._fields)
            self._val_segmentation = torch.zeros(fields, 2, device=self.device)

    def validation_step(self, batch, batch_idx):
        """Each rank contributes its own views, including an empty shard when needed."""
        name, count, views = batch
        scores = torch.zeros(len(VALIDATION_KEYS), device=self.device)
        if self.model.segmentation_heads:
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
            )
            if crop.targets is not None:
                result, logits = result
                stats, panel = self._segmentation(
                    crop, logits, target_validity(crop.raw, crop.valid), preview=seg_preview is None
                )
                if panel is not None:
                    seg_preview = panel
                segmentation += stats.detached()
                del logits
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
        finite = torch.isfinite(scores).all()
        if self.model.segmentation_heads:
            # Even ranks with no local labeled view must take part in this reduction.
            totals = self.trainer.strategy.reduce(segmentation, reduce_op="sum")
            self._val_segmentation += totals
            finite &= torch.isfinite(totals).all()
        ok = self.trainer.strategy.reduce(finite.int(), reduce_op="min")
        if not ok.item():
            raise FloatingPointError(
                f"Non-finite validation metrics for {name} at step {self.global_step}"
            )
        if self.trainer.sanity_checking:
            return None
        # Lightning averages ranks; adjust for short or empty shards.
        scores = dict(zip(VALIDATION_KEYS, scores * (self.trainer.world_size / count), strict=True))
        # Each validation batch represents one dataset regardless of its view count.
        metrics = {f"val/{name}/{key}": value for key, value in scores.items()}
        metrics[MONITOR] = scores["corrected/mae"]
        if self.model.segmentation_heads:
            metrics.update(SegmentationStats(*totals).metrics(f"val/{name}"))
        if self.logger:
            metrics["step"] = self.global_step
        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=True,
            logger=bool(self.logger),
        )
        return {"preview": preview, "seg_preview": seg_preview}

    def on_validation_epoch_end(self):
        if not self.model.segmentation_heads or self.trainer.sanity_checking:
            return
        stats = SegmentationStats(*self._val_segmentation)
        if not stats.counts.all():
            raise ValueError("Validation requires supported foreground and medial targets")
        metrics = stats.metrics("val")
        metrics[SFT_MONITOR] = (stats.losses / stats.counts).mean()
        self.log_dict(metrics, on_epoch=True, sync_dist=True, logger=bool(self.logger))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["schedule_steps"] = self.schedule_steps
        # Weights-only best files omit callback state. A best may be newer than last.
        if "optimizer_states" not in checkpoint:
            for callback in self.trainer.checkpoint_callbacks:
                if isinstance(callback, BestCheckpoint):
                    checkpoint["best_checkpoint"] = callback.state_dict()
                    break

    def on_load_checkpoint(self, checkpoint):
        self._initialized = True
        saved = self.saved_hparams(checkpoint["hyper_parameters"])
        if saved.get("segmentation", False) != bool(self.model.segmentation_heads):
            raise ValueError("Resume config changed: segmentation")
        for key, value in self.hparams.items():
            if key != "init" and saved.get(key) != value:
                raise ValueError(f"Resume config changed: {key}={saved.get(key)}")
        self.hparams.init = saved["init"]
        self.schedule_steps = checkpoint["schedule_steps"]
        if type(self.schedule_steps) is not int or self.schedule_steps < 1:
            raise ValueError("Invalid learning-rate schedule horizon")
