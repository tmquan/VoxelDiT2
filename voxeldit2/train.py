"""LightningCLI entry point for continued pretraining and held-out validation."""

import math
import sys
from pathlib import Path

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar
from pytorch_lightning.callbacks.progress import ProgressBar
from pytorch_lightning.callbacks.progress.rich_progress import RichProgressBarTheme
from pytorch_lightning.cli import LightningCLI
from pytorch_lightning.plugins.io import CheckpointIO

from .iso4nm.callbacks.checkpoint import (
    AtomicCheckpointIO,
    BestCheckpoint,
    LastCheckpoint,
    RunConfig,
)
from .iso4nm.callbacks.tensorboard import CPTLogging
from .iso4nm.datasets import CPTDataModule
from .iso4nm.models import load_pixeldit2
from .iso4nm.modules import VoxelDiT2CPTModule
from .iso4nm.modules.cpt import PRECISIONS


def check_inputs(model, data):
    """Check shapes and real crops without constructing a Trainer or writing a run."""
    if model.hparams.init is None:
        print("Initialization: scratch")
    else:
        print(f"Local initializer: {load_pixeldit2(model.model, model.hparams.init)}")
    data.check_inputs()
    print(f"CUDA devices: {torch.cuda.device_count()}")


class CPTTrainer(Trainer):
    def _run_sanity_check(self):
        # shortcut: Lightning 2.6 skips restored sanity; drop this hook when upstream supports it.
        loop = self.fit_loop.epoch_loop.val_loop
        if not (self.ckpt_path and self.num_sanity_val_steps and loop.restarting):
            return super()._run_sanity_check()
        progress = loop.state_dict()
        loop.restarting = False
        try:
            super()._run_sanity_check()
        finally:
            loop.load_state_dict(progress)


class CPTCLI(LightningCLI):
    @staticmethod
    def subcommands():
        commands = LightningCLI.subcommands()
        return {name: commands[name] for name in ("fit", "validate")}

    def add_arguments_to_parser(self, parser):
        parser.link_arguments("seed_everything", "model.seed")
        parser.link_arguments("seed_everything", "data.seed")
        parser.link_arguments("model.crop", "data.crop")
        parser.link_arguments("data.steps_per_epoch", "trainer.val_check_interval")
        parser.add_argument("--save_every", type=int, default=1000)
        parser.add_argument("--check", action="store_true", help="Check local inputs and exit")

    def parse_arguments(self, parser, args):
        super().parse_arguments(parser, args)
        cfg = self.config[self.config.subcommand]
        if cfg.model.init is None:
            # YAML also parses "~" and comment-only strings as null. Never let a
            # malformed path override turn a configured EMA run into a scratch run.
            argv = sys.argv[1:] if args is None else args
            if isinstance(argv, list):
                for i, arg in enumerate(argv):
                    key, sep, value = arg.partition("=")
                    if key == "--model.init" and (value if sep else argv[i + 1]) != "null":
                        raise ValueError("Use --model.init=null to explicitly request scratch")
        # Let Trainer restore once, under the run lock. CLI would otherwise load the
        # entire optimizer on every rank and overwrite requested model arguments.
        self.restore_path = cfg.pop("ckpt_path", None)

    def before_instantiate_classes(self):
        cfg = self.config[self.subcommand]
        cfg.ckpt_path = self.restore_path
        trainer = cfg.trainer
        if trainer.precision is None:
            gpu = trainer.accelerator in ("auto", "gpu", "cuda") and torch.cuda.is_available()
            trainer.precision = "bf16-mixed" if gpu else "32-true"
        if trainer.precision not in PRECISIONS:
            raise ValueError(f"CPT supports only {PRECISIONS}")
        if not trainer.default_root_dir or not str(trainer.default_root_dir).strip():
            raise ValueError("Set a nonempty --trainer.default_root_dir")
        trainer.default_root_dir = str(Path(trainer.default_root_dir).expanduser())
        if cfg.check and (self.subcommand != "fit" or cfg.ckpt_path is not None):
            raise ValueError("Use fit --check without --ckpt_path")
        if self.subcommand == "validate" and not cfg.ckpt_path:
            raise ValueError("validate requires an explicit --ckpt_path to a native .ckpt")
        if cfg.ckpt_path is not None:
            path = Path(cfg.ckpt_path).expanduser()
            if path.suffix != ".ckpt":
                raise ValueError("Use an explicit native .ckpt path; .pt is inference-only")
            if (
                self.subcommand == "fit"
                and path.resolve()
                != (Path(trainer.default_root_dir).expanduser() / "last.ckpt").resolve()
            ):
                raise ValueError("Resume requires --ckpt_path <trainer.default_root_dir>/last.ckpt")
            if not path.is_file():
                raise FileNotFoundError(path)
            cfg.ckpt_path = str(path)
        if self.subcommand == "fit":
            if trainer.fast_dev_run and cfg.ckpt_path:
                raise ValueError("Use a normal fit to resume from last.ckpt")
            if trainer.max_steps < 1 or cfg.save_every < 1 or trainer.log_every_n_steps < 1:
                raise ValueError("max_steps, save_every and log_every_n_steps must be positive")
            if trainer.num_sanity_val_steps < 0:
                raise ValueError("num_sanity_val_steps must be nonnegative")
            if trainer.accumulate_grad_batches != 1 or trainer.overfit_batches:
                raise ValueError("CPT requires one update per batch without overfit_batches")
            if trainer.gradient_clip_algorithm not in (None, "norm") or (
                trainer.gradient_clip_val is not None
                and (not math.isfinite(trainer.gradient_clip_val) or trainer.gradient_clip_val < 0)
            ):
                raise ValueError("CPT requires nonnegative finite gradient norm clipping")
            limits = trainer.limit_train_batches, trainer.limit_val_batches
            if trainer.check_val_every_n_epoch is not None or any(
                v is not None and not (isinstance(v, float) and v == 1.0) for v in limits
            ):
                raise ValueError("Set validation frequency using --data.steps_per_epoch")
        if trainer.use_distributed_sampler:
            raise ValueError("CPT shards its own views; set trainer.use_distributed_sampler=false")
        if cfg.check:
            with torch.device("meta"):
                model = VoxelDiT2CPTModule(**cfg.model.as_dict())
            check_inputs(model, CPTDataModule(**cfg.data.as_dict()))
            raise SystemExit(0)

    def instantiate_trainer(self, **kwargs):
        cfg = self.config_init[self.subcommand]
        callbacks = cfg.trainer.callbacks or []
        if not isinstance(callbacks, list):
            callbacks = [callbacks]
        if cfg.trainer.enable_progress_bar is not False and not any(
            isinstance(cb, ProgressBar) for cb in callbacks
        ):
            if sys.stdout.isatty() or sys.stderr.isatty():
                callbacks.append(
                    RichProgressBar(
                        theme=RichProgressBarTheme(metrics_format=".6g"),
                        console_kwargs={"stderr": not sys.stdout.isatty()},
                    )
                )
            else:
                kwargs["enable_progress_bar"] = False
        if not cfg.trainer.fast_dev_run:
            callbacks.append(CPTLogging(cfg.trainer.logger))
        if (
            self.subcommand == "fit"
            and not cfg.trainer.fast_dev_run
            and cfg.trainer.enable_checkpointing is not False
        ):
            root = Path(cfg.trainer.default_root_dir).resolve()
            for cb in callbacks:
                if (
                    isinstance(cb, ModelCheckpoint)
                    and cb.dirpath
                    and Path(cb.dirpath).resolve() == root
                    and (cb.save_last or cb.filename in ("last", "best"))
                ):
                    raise ValueError("CPT reserves last.ckpt and best.ckpt in the run directory")
            callbacks.extend([BestCheckpoint(root), LastCheckpoint(cfg.save_every)])
        else:
            kwargs["enable_checkpointing"] = False
        plugins = cfg.trainer.plugins or []
        if not isinstance(plugins, list):
            plugins = [plugins]
        if any(isinstance(plugin, CheckpointIO) for plugin in plugins):
            raise ValueError("CPT requires its atomic local CheckpointIO")
        # CPTLogging attaches the requested loggers only after sanity and restore succeed.
        return super().instantiate_trainer(
            callbacks=callbacks, plugins=[*plugins, AtomicCheckpointIO()], logger=False, **kwargs
        )


def main(args=None):
    return CPTCLI(
        VoxelDiT2CPTModule,
        CPTDataModule,
        trainer_class=CPTTrainer,
        args=args,
        seed_everything_default=42,
        auto_configure_optimizers=False,
        load_from_checkpoint_support=False,
        save_config_callback=RunConfig,
        trainer_defaults={
            "default_root_dir": "outputs/cpt_lightning",
            "max_steps": 100000,
            "log_every_n_steps": 10,
            "num_sanity_val_steps": 2,
            "gradient_clip_val": 1.0,
            "check_val_every_n_epoch": None,
            "reload_dataloaders_every_n_epochs": 1,
            "use_distributed_sampler": False,
        },
    )


if __name__ == "__main__":
    main()
