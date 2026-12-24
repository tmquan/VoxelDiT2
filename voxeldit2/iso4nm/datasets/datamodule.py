"""Deterministic pre-batched crops and equally weighted validation groups."""

import h5py
import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader, DistributedSampler

from ..transforms import validate_grid
from .lazy import Crops


class _CropSampler(DistributedSampler):
    """Shard absolute batch indices, even when Trainer reuses the loader."""

    def __init__(self, trainer, interval):
        self.trainer = trainer
        self.interval = interval
        world = trainer.world_size
        super().__init__(
            range(world * interval), num_replicas=world, rank=trainer.global_rank, shuffle=False
        )

    def __iter__(self):
        first = self.trainer.global_step
        stop = (self.trainer.current_epoch + 1) * self.interval
        if self.trainer.max_steps >= 0:
            stop = min(stop, self.trainer.max_steps)
        return iter(
            range(
                first * self.num_replicas + self.rank, stop * self.num_replicas, self.num_replicas
            )
        )

    def __len__(self):
        # The restored loop already counts batches consumed before interruption.
        if self.trainer.max_steps < 0:
            return self.interval
        remaining = self.trainer.max_steps - self.trainer.current_epoch * self.interval
        return max(0, min(self.interval, remaining))


class _CropLoader(DataLoader):
    """Lightning state is based on completed updates, never worker prefetch."""

    def state_dict(self):
        return {"step": self.sampler.trainer.global_step}

    def load_state_dict(self, state_dict):
        if state_dict["step"] != self.sampler.trainer.global_step:
            raise ValueError("Checkpoint crop and optimizer step disagree")


class CPTDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_root: str,
        datasets: dict[str, dict],
        crop: int,
        seed: int,
        batch_size: int = 2,
        workers: int = 16,
        steps_per_epoch: int = 500,
    ):
        super().__init__()
        validate_grid(crop)
        if not data_root.strip() or not datasets:
            raise ValueError("data_root and datasets must be nonempty")
        if batch_size < 1 or workers < 0 or steps_per_epoch < 1 or seed < 0:
            raise ValueError(
                "Use positive batch_size and steps_per_epoch, nonnegative workers and seed"
            )
        self.save_hyperparameters(logger=False)

    def setup(self, stage):
        if stage == "fit":
            self.train_set = Crops(self.hparams, True)
        self.val_set = Crops(self.hparams, False)

    def state_dict(self):
        return {
            "world_size": self.trainer.world_size,
            "train": list(self.train_set.manifest.items()) if hasattr(self, "train_set") else [],
            "val": list(self.val_set.manifest.items()),
        }

    def load_state_dict(self, state_dict):
        if self.trainer.state.fn == "fit" and state_dict != self.state_dict():
            raise ValueError("Changed input manifest or world size; cannot safely resume")

    def train_dataloader(self):
        return _CropLoader(
            self.train_set,
            sampler=_CropSampler(self.trainer, self.hparams.steps_per_epoch),
            batch_size=None,
            num_workers=self.hparams.workers,
            pin_memory=self.trainer.strategy.root_device.type == "cuda",
        )

    def validation_group(self, group, *, sanity=False):
        indices = self.val_set.validation_indices(group)
        world = self.trainer.world_size
        if sanity:
            indices = indices[:world]
        views = [
            (view, self.val_set[indices[view]])
            for view in range(self.trainer.global_rank, len(indices), world)
        ]
        return self.val_set.groups[group][0], len(indices), views

    def _collate_group(self, group):
        return self.validation_group(group, sanity=self.trainer.sanity_checking)

    def val_dataloader(self):
        # All ranks participate in each group reduction, including ranks with no view.
        groups = range(len(self.val_set.groups))
        return DataLoader(
            groups,
            batch_size=None,
            collate_fn=self._collate_group,
            sampler=DistributedSampler(groups, num_replicas=1, rank=0, shuffle=False),
        )

    def check_inputs(self):
        self.setup("fit")
        for label, data in (("Training", self.train_set), ("Validation", self.val_set)):
            print(f"{label}: {len(data.manifest)} volumes")
            data.check_crops()
            for name, entry in data.manifest.items():
                z, y, x = (n // 2 for n in entry["shape"])
                with h5py.File(data.root / name, "r") as f:
                    sample = f["main"][
                        max(0, z - 1) : z + 1, max(0, y - 128) : y + 128, max(0, x - 128) : x + 128
                    ]
                lo, hi = entry["bounds"]
                clipped = np.count_nonzero((sample < lo) | (sample > hi))
                print(
                    f"  {name}: {entry['spacing']} nm, range {lo:g}–{hi:g}, "
                    f"center sample clipped {clipped}/{sample.size}"
                )
