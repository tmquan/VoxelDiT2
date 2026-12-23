"""Distributed continued pretraining and validation of the raw EM model."""

import fcntl
import math
import os
import sys
import time
from contextlib import ExitStack
from functools import partial
from itertools import chain
from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import RichProgressBar
from pytorch_lightning.callbacks.progress.rich_progress import RichProgressBarTheme
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader

from ..callbacks import capture_panel, log_panel, log_training, log_validation
from ..datasets import Crops
from ..inference import reconstruct
from ..losses import flow_loss, rotated_prediction
from ..metrics import VALIDATION_KEYS, backprojection, reconstruction_metrics
from ..models import VoxelDiT2, load_pixeldit2
from ..transforms import (
    FINE,
    fill_sections,
    grid_validity,
    match_measurements,
    measured,
    observed_samples,
    resample,
    target_validity,
    valid_mean,
)


def average(values):
    if dist.is_initialized():
        dist.all_reduce(values)
        values /= dist.get_world_size()
    return values


def _require_finite(tensors, device, what):
    # Reduce a single flag so a failing worker cannot leave peers waiting at a barrier.
    ok = torch.stack([torch.isfinite(t).all().to(device) for t in tensors]).all().int()
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise FloatingPointError(f"Non-finite {what}; previous checkpoint left intact")


def _save_checkpoint(path, state):
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(path)


def _learning_rate(step, peak, warmup, schedule_steps):
    # Extending a run must not rewind its cosine decay or restart its warmup.
    step = min(step, schedule_steps)
    progress = max(0, step - warmup) / max(1, schedule_steps - warmup)
    warm = min(1.0, step / max(1, warmup))
    return peak * warm * (0.55 + 0.45 * math.cos(math.pi * progress))


def _restore_adamw(optimizer, saved, step):
    # AdamW silently initializes missing slots on the next update.
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        raise ValueError("Missing AdamW optimizer state")
    groups = saved.get("param_groups")
    if not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict):
        raise ValueError("Expected one AdamW optimizer parameter group")
    expected = optimizer.state_dict()["param_groups"][0]
    for key in ("params", "betas", "eps", "weight_decay", "amsgrad", "maximize"):
        if groups[0].get(key) != expected[key]:
            raise ValueError(f"Incompatible AdamW optimizer group: {key}")
    if set(expected["params"]) != saved["state"].keys():
        raise ValueError("Incomplete AdamW optimizer state")
    for index, param in zip(expected["params"], optimizer.param_groups[0]["params"], strict=True):
        slot = saved["state"][index]
        if not isinstance(slot, dict) or not torch.is_tensor(slot.get("step")):
            raise ValueError(f"Missing optimizer step for parameter {index}")
        if slot["step"].ndim != 0 or slot["step"].item() != step:
            raise ValueError(f"Expected optimizer step {step} for parameter {index}")
        for key in ("exp_avg", "exp_avg_sq"):
            if not torch.is_tensor(slot.get(key)) or slot[key].shape != param.shape:
                raise ValueError(f"Invalid optimizer {key} for parameter {index}")
    optimizer.load_state_dict(saved)


def train(cfg, device, rank, world, resume):
    out = Path(cfg["output"]).expanduser()
    last = out / "last.pt"
    with ExitStack() as run:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            # A separate torchrun has its own rank zero. Hold the lock until the writer closes.
            fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
            run.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another training job owns {out}") from exc
            if not resume and last.exists():
                raise FileExistsError(f"{last} exists: use --resume or choose a new output=...")
            if not resume and any(out.iterdir()):
                previous = out / "config.yaml"
                saved = OmegaConf.load(previous) if previous.is_file() else None
                if OmegaConf.is_dict(saved):
                    saved.setdefault("num_sanity_val_steps", cfg["num_sanity_val_steps"])
                if saved != cfg or (out / "best.pt").exists():
                    raise FileExistsError(f"Unrelated files in {out}; use a new output=...")
                print("No completed checkpoint; restarting from step 1.", flush=True)
        if resume:
            # Only rank zero holds the lock; all workers must restore or start together.
            nonempty = torch.tensor(rank == 0 and any(out.iterdir()), device=device)
            if world > 1:
                dist.broadcast(nonempty, src=0)
            resume = nonempty.item()
            if resume and not last.is_file():
                raise FileNotFoundError(
                    f"No checkpoint at {last}; refusing to restart in a nonempty directory. "
                    "If the first save was interrupted, retry without --resume."
                )
            if rank == 0 and not resume:
                print(f"--resume: {out} is empty; starting a new run at step 1.", flush=True)
        torch.manual_seed(cfg["seed"])
        module = VoxelDiT2CPTModule(cfg, rank, world, last, resume)
        bar = RichProgressBar(
            theme=RichProgressBarTheme(metrics_format=".6g"),
            console_kwargs={"stderr": not sys.stdout.isatty()},
        )
        if not (sys.stdout.isatty() or sys.stderr.isatty()):
            bar.disable()
        devices = int(os.environ.get("LOCAL_WORLD_SIZE", world))
        interval = cfg["eval_every"]
        trainer = pl.Trainer(
            accelerator=device.type,
            devices=devices,
            num_nodes=world // devices,
            strategy=DDPStrategy(gradient_as_bucket_view=True) if world > 1 else "auto",
            callbacks=[bar],
            max_epochs=math.ceil(cfg["steps"] / interval) - module.start // interval,
            reload_dataloaders_every_n_epochs=1,
            use_distributed_sampler=False,
            num_sanity_val_steps=cfg["num_sanity_val_steps"],
            enable_checkpointing=False,
            enable_model_summary=False,
            logger=False,
        )
        try:
            trainer.fit(module)
        finally:
            if module.writer is not None:
                module.writer.close()


class VoxelDiT2CPTModule(pl.LightningModule):
    """One Lightning epoch ends at the next absolute validation step."""

    def __init__(self, cfg, rank, world, last, resume):
        super().__init__()
        self.automatic_optimization = False
        self.train_set = Crops(cfg, True, with_mask=True)
        self.val_set = Crops(cfg, False, with_mask=True)
        self.manifest = {
            "train": list(self.train_set.manifest.items()),
            "val": list(self.val_set.manifest.items()),
        }
        self.last = last
        self.best = last.with_name("best.pt")
        self.best_mae = math.inf
        self.unmasked_best = False
        self.validation_maes = []
        self.writer = None
        self.train_panels = {}
        # Rich redirects print() during live updates. Keep redirected stdout plain for cpt.log.
        self.report = partial(print, file=None if sys.stdout.isatty() else sys.stdout, flush=True)
        self.start = 0
        self.schedule_steps = cfg["steps"]
        self.optimizer_state = None
        if resume:
            state = torch.load(last, weights_only=True, mmap=True, map_location="cpu")
            if state.get("manifest") != self.manifest:
                raise ValueError("Missing or changed input manifest; cannot safely resume this run")
            for key in ("model", "crop", "batch_size", "seed", "datasets", "lr", "warmup"):
                if cfg[key] != state["config"][key]:
                    raise ValueError(f"Resume config changed: {key}")
            for key in ("rotation_weight", "rotation_every", "section_dropout"):
                if key in state["config"] and cfg[key] != state["config"][key]:
                    raise ValueError(f"Resume config changed: {key}")
            # Checkpoints from before the sampler was configurable always used one step.
            saved_steps = state["config"].get("val_diffusion_steps", 1)
            if cfg["val_diffusion_steps"] != saved_steps:
                raise ValueError(
                    f"Resume requires val_diffusion_steps={saved_steps} to keep validation comparable"
                )
            if state["world"] != world:
                raise ValueError("Resume with the original number of workers/GPU ranks")
            cfg = {**cfg, "init": state["config"]["init"]}
            self.schedule_steps = state.get("schedule_steps", state["config"]["steps"])
            self.start = state["step"]
            if type(self.start) is not int or self.start < 1:
                raise ValueError("Expected a positive checkpoint step")
            if self.start >= cfg["steps"]:
                raise ValueError(f"Already at step {self.start}; increase steps=... to continue")
            self.optimizer_state = state.get("optimizer")
            # A validation-only save can be newer than the latest optimizer checkpoint.
            if rank == 0 and self.best.exists():
                best = torch.load(self.best, weights_only=True, mmap=True, map_location="cpu")
                keys = ("model", "crop", "seed", "datasets", "val_diffusion_steps")
                if best.get("manifest") != self.manifest or any(
                    cfg[key] != best["config"][key] for key in keys
                ):
                    raise ValueError(f"Incompatible validation checkpoint: {self.best}")
                self.best_mae = best["mean_corrected_mae"]
                if not math.isfinite(self.best_mae) or self.best_mae < 0:
                    raise ValueError(f"Invalid validation MAE in {self.best}")
                if not best.get("masked_validation", False):
                    # The old score included damaged sections, so it cannot rank new weights.
                    self.unmasked_best = True
                    self.best_mae = math.inf
        self.cfg = cfg
        self.model = VoxelDiT2(**cfg["model"])
        if resume:
            self.model.load_state_dict(state["model"])
        elif rank == 0:
            source = "scratch" if cfg["init"] is None else load_pixeldit2(self.model, cfg["init"])
            self.report(f"Initialization: {source}")

    @property
    def step(self):
        return self.start + self.global_step

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg["lr"],
            betas=(0.9, 0.99),
            fused=self.device.type == "cuda",
        )
        if self.start:
            _restore_adamw(optimizer, self.optimizer_state, self.start)
            self.optimizer_state = None
            self._check_training_state(optimizer, self.start)
        return optimizer

    def train_dataloader(self):
        world = self.trainer.world_size
        interval = self.cfg["eval_every"]
        stop = min((self.step // interval + 1) * interval, self.cfg["steps"])
        return DataLoader(
            self.train_set,
            sampler=range(world * self.step + self.global_rank, world * stop, world),
            batch_size=None,
            num_workers=self.cfg["workers"],
            pin_memory=self.device.type == "cuda",
        )

    def val_dataloader(self):
        # Each rank handles its own views of the same group before the score reduction.
        return DataLoader(range(len(self.val_set.groups)), batch_size=None)

    def on_train_start(self):
        # Lightning has now restored the optimizer on every rank.
        if self.trainer.is_global_zero:
            from torch.utils.tensorboard import SummaryWriter

            out = self.last.parent
            if self.start:
                self.report(f"Resuming {self.last} at step {self.start}")
            purge = self.start + 1 if (out / "config.yaml").exists() else None
            OmegaConf.save(self.cfg, out / "config.yaml")
            self.writer = SummaryWriter(str(out), purge_step=purge)
            if self.unmasked_best:
                self.report(
                    "Switching to masked validation. The old best will be preserved as best_unmasked.pt."
                )
                self.writer.add_text(
                    "val/protocol",
                    "Exclude defective sections from this step onward.",
                    self.start + 1,
                )
            self.report(
                f"VoxelDiT2 CPT | {sum(p.numel() for p in self.parameters()):,} parameters | "
                f"{self.cfg['crop']}³ | {self.trainer.world_size} ranks × "
                f"{self.cfg['batch_size']} crops | {out}"
            )
        self.last_log, self.clock = self.start, time.monotonic()
        self.stats = torch.zeros(6, device=self.device)
        self.rotation_probes = 0

    def training_step(self, batch, batch_idx):
        name, raw, spacing, observed, valid = batch
        cfg, step = self.cfg, self.step + 1
        supervised = target_validity(raw, valid)

        def capture(x1, state, pred, t, dropped):
            panel = capture_panel(
                raw,
                spacing,
                observed,
                x1,
                pred,
                state=state,
                t=t,
                valid=supervised,
                dropped=dropped[0].item(),
            )
            self.train_panels[name] = step, panel

        lr = _learning_rate(step, cfg["lr"], cfg["warmup"], self.schedule_steps)
        optimizer = self.optimizers()
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        probe, remainder = divmod(step, cfg["rotation_every"])
        weight = cfg["rotation_weight"] if remainder == 0 else 0
        loss, mae, seam, rotation, dropped = flow_loss(
            self.model,
            raw,
            spacing,
            observed,
            cfg["crop"],
            self.model.patch,
            cfg["seed"] + (step - 1) * self.trainer.world_size + self.global_rank,
            valid=valid,
            section_dropout=cfg["section_dropout"],
            rotation_weight=weight,
            rotation_plane=probe - 1,
            on_prediction=capture if self.writer and name not in self.train_panels else None,
        )
        _require_finite((loss,), self.device, f"loss at step {step}")
        self.manual_backward(loss)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if self.trainer.progress_bar_callback.is_enabled:
            self.log_dict(
                {"step": step, "loss": loss.detach(), "native_mae": mae, "lr": lr},
                prog_bar=True,
                logger=False,
                rank_zero_only=True,
                batch_size=len(raw),
            )
        self.stats += torch.stack(
            (loss.detach(), mae, seam, dropped, (~supervised).float().mean(), rotation)
        )
        self.rotation_probes += int(weight > 0)
        if step == cfg["steps"] or step == self.start + 1 or step % cfg["log_every"] == 0:
            count = step - self.last_log
            values = average(self.stats / count).tolist()
            rotation_sum = values.pop() * count
            rotation_mae = rotation_sum / self.rotation_probes if self.rotation_probes else None
            elapsed = (time.monotonic() - self.clock) / count
            if self.writer:
                log_training(self.writer, step, values, lr, rotation_mae)
                self.report(
                    f"step={step}/{cfg['steps']} loss={values[0]:.6f} native_mae={values[1]:.5f}"
                    f" lr={lr:.3g} {elapsed:.2f}s/step"
                )
            self.stats.zero_()
            self.rotation_probes = 0
            self.last_log, self.clock = step, time.monotonic()

    def validation_step(self, batch, batch_idx):
        dataset, step = self.val_set, self.step
        diffusion_steps = self.cfg["val_diffusion_steps"]
        sampler = f"{diffusion_steps} Euler step{'s' if diffusion_steps != 1 else ''} + correction"
        name = dataset.groups[batch][0]
        indices = dataset.validation_indices(batch)
        if self.trainer.sanity_checking:
            # A Lightning batch here represents a dataset group. Probe one view per rank.
            indices = indices[: self.trainer.world_size]
            if self.trainer.is_global_zero:
                self.report(f"Sanity check: {name}, {sampler}")
        elif self.writer and batch_idx == 0:
            self.report(f"step={step} validation: {sampler}")
        scores = torch.zeros(len(indices), len(VALIDATION_KEYS), device=self.device)
        for view in range(self.global_rank, len(indices), self.trainer.world_size):
            _, raw, spacing, observed, valid = dataset[indices[view]]
            raw = raw.to(self.device)
            if valid is not None:
                valid = valid.to(self.device)
            # Only the degraded samples are available to either reconstruction method.
            samples, sample_mask = observed_samples(raw, spacing, observed, dataset.side, valid)
            x1 = resample(samples, observed, FINE, (dataset.side,) * 3)
            pred = reconstruct(self.model, x1, observed, steps=diffusion_steps)
            corrected = match_measurements(pred, samples, observed, valid=sample_mask)
            metrics = reconstruction_metrics(
                {
                    "trilinear": x1,
                    "backprojection": backprojection(x1, samples, observed, sample_mask),
                    "model": pred,
                    "corrected": corrected,
                },
                raw,
                spacing,
                valid,
            )
            # Also exercise export conditions: no synthetic degradation or forward noise.
            native_input = resample(fill_sections(raw, valid), spacing, FINE, (dataset.side,) * 3)
            native = reconstruct(self.model, native_input, spacing, steps=diffusion_steps)
            supervised = target_validity(raw, valid)
            y, target = measured(native, raw, spacing)
            metrics["native_input/mae"] = valid_mean((y - target).abs(), supervised)
            y, target = measured(
                match_measurements(native, raw, spacing, valid=valid), raw, spacing
            )
            metrics["native_input/corrected_mae"] = valid_mean((y - target).abs(), supervised)
            rotated = rotated_prediction(
                lambda x, pitch: reconstruct(self.model, x, pitch, steps=diffusion_steps),
                native_input,
                spacing,
                view,
            )
            fine_mask = grid_validity(supervised, spacing, FINE, native.shape[-3:])
            metrics["native_input/rotation_mae"] = valid_mean((native - rotated).abs(), fine_mask)
            metrics["invalid_fraction"] = (~supervised).float().mean()
            scores[view] = torch.stack([metrics[key] for key in VALIDATION_KEYS])
            if view == 0 and self.writer:
                panel = capture_panel(
                    raw, spacing, observed, x1, corrected, steps=diffusion_steps, valid=supervised
                )
        if dist.is_initialized():
            dist.all_reduce(scores)
        if not torch.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite validation metrics for {name} at step {step}")
        if self.writer:
            row = dict(zip(VALIDATION_KEYS, scores.mean(0).tolist(), strict=True))
            self.validation_maes.append(row["corrected/mae"])
            log_validation(self.writer, step, name, row, panel)
            self.report(
                f"step={step} {name} native " + " ".join(f"{k}={v:.4f}" for k, v in row.items())
            )

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if not self.trainer.is_last_batch:
            self._save_if_due()

    def on_train_epoch_end(self):
        if self.writer:
            for name, (sample_step, panel) in self.train_panels.items():
                log_panel(self.writer, self.step, "train", name, panel, sample_step=sample_step)
            self.train_panels.clear()
        # Never publish an interval's last step before validation succeeds.
        self._save_if_due(validated=True)

    def _check_training_state(self, optimizer, step):
        moments = (
            value
            for slot in optimizer.state.values()
            for value in slot.values()
            if torch.is_tensor(value)
        )
        _require_finite(
            chain(self.model.state_dict().values(), moments),
            self.device,
            f"training state at step {step}",
        )

    def _save_if_due(self, *, validated=False):
        step = self.step
        save_last = step in (1, self.cfg["steps"]) or step % self.cfg["save_every"] == 0
        if not save_last and not validated:
            return
        # All ranks check the state, even if only rank zero knows the previous best.
        optimizer = self.optimizers(use_pl_optimizer=False)
        self._check_training_state(optimizer, step)
        if self.writer:
            snapshot = {
                "step": step,
                "config": self.cfg,
                "manifest": self.manifest,
                "model": self.model.state_dict(),
            }
            if save_last:
                self.report(f"Saving {self.last} at step {step}...")
                _save_checkpoint(
                    self.last,
                    {
                        **snapshot,
                        "schedule_steps": self.schedule_steps,
                        "world": self.trainer.world_size,
                        "optimizer": optimizer.state_dict(),
                    },
                )
                self.report(f"Saved {self.last} at step {step}")
            if validated:
                mae = sum(self.validation_maes) / len(self.validation_maes)
                self.validation_maes.clear()
                self.writer.add_scalar("val/mean_corrected_mae", mae, step)
                self.report(f"step={step} mean_corrected_mae={mae:.6f}")
                if mae < self.best_mae:
                    if self.unmasked_best:
                        archive = self.best.with_name("best_unmasked.pt")
                        if not archive.exists() or not archive.samefile(self.best):
                            os.link(self.best, archive)
                        self.unmasked_best = False
                    _save_checkpoint(
                        self.best,
                        {**snapshot, "mean_corrected_mae": mae, "masked_validation": True},
                    )
                    self.best_mae = mae
                    self.report(f"New best: {self.best} at step {step}")
            self.writer.flush()
        if self.trainer.world_size > 1:
            dist.barrier()
