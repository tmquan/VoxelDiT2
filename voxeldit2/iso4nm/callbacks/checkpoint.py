"""Local run ownership and safety checks around Lightning's native checkpoints."""

import fcntl
import math
import os
import sys
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from pytorch_lightning.callbacks import Callback, Checkpoint, ModelCheckpoint
from pytorch_lightning.cli import SaveConfigCallback
from pytorch_lightning.plugins.io import TorchCheckpointIO

from ..metrics import MONITOR


class AtomicCheckpointIO(TorchCheckpointIO):
    """Stream large checkpoints to a sibling file, not a second in-memory buffer."""

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        if storage_options is not None:
            raise TypeError("Only local checkpoints are supported")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
            try:
                torch.save(checkpoint, temp)
                temp.close()
                os.replace(temp.name, path)
            finally:
                Path(temp.name).unlink(missing_ok=True)

    def load_checkpoint(self, path, map_location=None, weights_only=None):
        if Path(path).suffix != ".ckpt":
            raise ValueError("Expected a native joint .ckpt file")
        state = torch.load(path, map_location=map_location or "cpu", mmap=True, weights_only=True)
        required = {"pytorch-lightning_version", "schedule_steps", "hyper_parameters", "state_dict"}
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError("Expected a native joint Lightning checkpoint")
        return state


class BestCheckpoint(ModelCheckpoint):
    """Rank only complete validation passes and preserve a newer on-disk best."""

    def __init__(self, root):
        super().__init__(
            dirpath=root,
            filename="best",
            monitor=MONITOR,
            mode="min",
            save_top_k=1,
            save_weights_only=True,
            save_on_train_epoch_end=False,
            enable_version_counter=False,
        )

    def on_fit_start(self, trainer, pl_module):
        best = Path(self.dirpath) / "best.ckpt"
        if not trainer.ckpt_path or not best.exists():
            return
        saved = trainer.strategy.checkpoint_io.load_checkpoint(best)
        state = saved.get("best_checkpoint", {})
        score = state.get("best_model_score")
        data = trainer.datamodule
        if (
            saved.get(type(data).__qualname__) != data.state_dict()
            or saved["hyper_parameters"] != dict(pl_module.hparams)
            or state.get("monitor") != self.monitor
            or state.get("dirpath") != self.dirpath
            or score is None
            or not math.isfinite(score)
            or score < 0
            or state.get("best_k_models") != {str(best): score}
        ):
            raise ValueError(f"Incompatible validation checkpoint: {best}")
        self.load_state_dict(state)


def _check_finite(trainer, module):
    moments = (
        value
        for slot in trainer.optimizers[0].state.values()
        for value in slot.values()
        if torch.is_tensor(value)
    )
    tensors = chain(module.state_dict().values(), moments)
    ok = torch.stack([torch.isfinite(t).all().to(module.device) for t in tensors]).all()
    if not trainer.strategy.reduce(ok.int(), reduce_op="min").item():
        raise FloatingPointError(f"Non-finite training state at step {trainer.global_step}")


def _check_optimizer(optimizer, saved, step):
    # AdamW would silently initialize missing slots on the first resumed update.
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
        raise ValueError("Missing AdamW optimizer state")
    groups = saved.get("param_groups")
    if not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict):
        raise ValueError("Expected one AdamW optimizer parameter group")
    expected = optimizer.state_dict()["param_groups"][0]
    for key in ("params", "betas", "eps", "weight_decay", "amsgrad", "maximize", "initial_lr"):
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


class RunConfig(SaveConfigCallback):
    """Own the run directory and save the parsed configuration after fresh-fit sanity."""

    fd = None

    def setup(self, trainer, pl_module, stage):
        if stage != "fit":
            return
        root = Path(trainer.default_root_dir)
        error = None
        if trainer.is_global_zero:
            try:
                root.mkdir(parents=True, exist_ok=True)
                self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not self.config.ckpt_path and any(root.iterdir()):
                    raise FileExistsError(
                        f"Nonempty run directory {root}; use a new --trainer.default_root_dir "
                        "or explicitly resume its last.ckpt"
                    )
            except BlockingIOError:
                error = RuntimeError(f"Another training job owns {root}")
            except OSError as exc:
                error = exc
        error = trainer.strategy.broadcast(error)
        if error is not None:
            raise error

    def on_train_start(self, trainer, pl_module):
        if not trainer.ckpt_path:
            super().setup(trainer, pl_module, "fit")

    def teardown(self, trainer, pl_module, stage):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def on_exception(self, trainer, pl_module, exception):
        self.teardown(trainer, pl_module, trainer.state.fn)


class CheckpointIntegrity(Callback):
    """Validate training metadata before restore and the live optimizer before updates."""

    resume_step = None

    @staticmethod
    def _settings(trainer):
        algorithm = trainer.gradient_clip_algorithm
        return {
            "gradient_clip_val": trainer.gradient_clip_val,
            "gradient_clip_algorithm": algorithm.value if algorithm else "norm",
            "precision": trainer.precision,
        }

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint.update(self._settings(trainer))

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if trainer.state.fn != "fit":
            return
        step = checkpoint["global_step"]
        if (
            type(step) is not int
            or step < 1
            or (trainer.max_steps > 0 and step >= trainer.max_steps)
        ):
            raise ValueError(
                f"Invalid or completed checkpoint step {step}; increase --trainer.max_steps"
            )
        for key, expected in self._settings(trainer).items():
            if key not in checkpoint or checkpoint[key] != expected:
                raise ValueError(f"Missing or changed resume setting: {key}")
        data = trainer.datamodule
        if data is not None:
            if type(data).__qualname__ not in checkpoint:
                raise ValueError("Missing input manifest")
            for key in ("datasets", "label_pairs", "batch_size", "steps_per_epoch", "seed", "crop"):
                if checkpoint["datamodule_hyper_parameters"].get(key) != data.hparams.get(key):
                    raise ValueError(f"Resume config changed: {key}")
        schedulers = checkpoint.get("lr_schedulers", [])
        if len(schedulers) != 1 or schedulers[0].get("last_epoch") != step:
            raise ValueError(f"Expected scheduler step {step}")
        optimizers = checkpoint.get("optimizer_states", [])
        if len(optimizers) != 1:
            raise ValueError("Expected one AdamW optimizer state")
        self.resume_step = step
        self.saved_optimizer = optimizers[0]

    def on_fit_start(self, trainer, pl_module):
        if not trainer.ckpt_path:
            return
        if not self.resume_step:
            raise ValueError("Missing native training state; use last.ckpt")
        _check_optimizer(trainer.optimizers[0], self.saved_optimizer, self.resume_step)
        del self.saved_optimizer

    def on_train_start(self, trainer, pl_module):
        if not trainer.ckpt_path:
            return
        if self.resume_step != trainer.global_step:
            raise ValueError("Restored loop and optimizer step disagree")
        scheduler = pl_module.lr_schedulers()
        expected = pl_module.scheduled_lr(trainer.global_step + 1)
        group = trainer.optimizers[0].param_groups[0]
        if (
            scheduler.base_lrs != [pl_module.hparams.lr]
            or scheduler.get_last_lr() != [expected]
            or group["lr"] != expected
        ):
            raise ValueError(
                "Restored optimizer and scheduler learning rates must match the original schedule"
            )
        _check_finite(trainer, pl_module)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.state.fn == "fit" and not trainer.sanity_checking:
            _check_finite(trainer, pl_module)


class LastCheckpoint(Checkpoint):
    """Publish full native state only after any validation due at this step."""

    def __init__(self, every):
        self.every = every
        self.stdout = None if sys.stdout.isatty() else sys.stdout
        self.pending = False

    def on_train_start(self, trainer, pl_module):
        self.saved = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step == 1 or step == trainer.max_steps or step % self.every == 0:
            if trainer.is_last_batch or trainer.should_stop or step == trainer.max_steps:
                self.pending = True
            else:
                _check_finite(trainer, pl_module)
                self._save(trainer)

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.state.fn != "fit":
            return
        # Save after ranking but before Lightning counts the epoch, which it replays on resume.
        final_epoch = trainer.current_epoch + 1 == trainer.max_epochs
        if trainer.global_step > self.saved and (
            self.pending or final_epoch or trainer.should_stop
        ):
            self._save(trainer)
        self.pending = False

    def on_train_end(self, trainer, pl_module):
        # EarlyStopping can request a stop after validation.
        if trainer.global_step > self.saved:
            _check_finite(trainer, pl_module)
            self._save(trainer)

    def _save(self, trainer):
        path = Path(trainer.default_root_dir) / "last.ckpt"
        trainer.save_checkpoint(path, weights_only=False)
        self.saved = trainer.global_step
        if trainer.is_global_zero:
            print(f"Saved {path} at step {trainer.global_step}", file=self.stdout, flush=True)
