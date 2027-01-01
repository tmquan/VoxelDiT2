"""Deterministic pre-batched crops and equally weighted validation groups."""

import importlib.util
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import h5py
import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from ..transforms import validate_grid
from .lazy import ByteBatch, Crops


@dataclass
class _RawCrops(Dataset):
    crops: Crops

    def __getitem__(self, index):
        return self.crops.read_candidates(index)


def _prefetch(batches, crops, stream):
    """Overlap HDF5 retries and device work with training, bounded to two uint8 batches."""

    def prepare():
        candidates = next(batches, None)
        if candidates is None:
            return None
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            batch = crops.prepare(candidates, stream.device)
            return batch, stream.record_event()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="joint-input") as pool:
        pending = deque(pool.submit(prepare) for _ in range(2))
        while (ready := pending.popleft().result()) is not None:
            pending.append(pool.submit(prepare))
            batch, event = ready
            consumer = torch.cuda.current_stream(stream.device)
            consumer.wait_event(event)
            for tensor in (batch.crop.raw, batch.crop.valid, batch.crop.targets):
                if tensor is not None:
                    tensor.record_stream(consumer)
            yield batch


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

    _stream = None

    def __iter__(self):
        batches = super().__iter__()
        if not isinstance(self.dataset, _RawCrops):
            return batches
        device = self.sampler.trainer.strategy.root_device
        crops = self.dataset.crops
        if not self.num_workers:
            return (crops.prepare(batch, device) for batch in batches)
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        return _prefetch(batches, crops, self._stream)

    def state_dict(self):
        return {"step": self.sampler.trainer.global_step}

    def load_state_dict(self, state_dict):
        if state_dict["step"] != self.sampler.trainer.global_step:
            raise ValueError("Checkpoint crop and optimizer step disagree")


class JointDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data_root: str,
        datasets: dict[str, dict],
        crop: int,
        seed: int,
        label_pairs: list[dict[str, str]],
        batch_size: int = 2,
        workers: int = 24,
        steps_per_epoch: int = 500,
        gpu_targets: bool = True,
        target_cache: str | None = "outputs/joint_targets",
    ):
        super().__init__()
        validate_grid(crop)
        if not data_root.strip() or not datasets:
            raise ValueError("data_root and datasets must be nonempty")
        if not label_pairs:
            raise ValueError("Joint training and validation require data.label_pairs")
        if batch_size < 1 or workers < 0 or steps_per_epoch < 1 or seed < 0:
            raise ValueError(
                "Use positive batch_size and steps_per_epoch, nonnegative workers and seed"
            )
        if type(gpu_targets) is not bool:
            raise ValueError("gpu_targets must be boolean")
        if target_cache is not None and not target_cache.strip():
            raise ValueError("target_cache must be a directory or null")
        self.save_hyperparameters(logger=False)

    def setup(self, stage):
        cuda = self.trainer is not None and self.trainer.strategy.root_device.type == "cuda"
        if self.hparams.gpu_targets and cuda:
            if not all(importlib.util.find_spec(name) for name in ("cupy", "cucim")):
                raise ModuleNotFoundError("gpu_targets needs CuPy and cuCIM; see INSTALLATION.md")
        # Cache fixed views within a per-rank budget, including any native targets.
        self._val_cache = {}
        self._val_bytes_left = 256 * 2**20 if stage == "fit" else 0
        if stage == "fit":
            self.train_set = Crops(self.hparams, True)
        self.val_set = Crops(self.hparams, False)

    def teardown(self, stage):
        self._val_cache.clear()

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
        workers = self.hparams.workers
        cuda = self.trainer.strategy.root_device.type == "cuda"
        return _CropLoader(
            _RawCrops(self.train_set) if cuda else self.train_set,
            sampler=_CropSampler(self.trainer, self.hparams.steps_per_epoch),
            batch_size=None,
            num_workers=workers,
            persistent_workers=workers > 0 and not self.trainer.reload_dataloaders_every_n_epochs,
            pin_memory=cuda,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return batch.normalized() if isinstance(batch, ByteBatch) else batch

    def _validation_crop(self, index):
        # The validation loader has no subprocesses, so this already runs on the rank.
        device = self.trainer.strategy.root_device
        if device.type != "cuda":
            return self.val_set[index]
        batch = self._val_cache.get(index)
        if batch is None:
            batch = self.val_set.prepare(self.val_set.read_candidates(index), device)
            tensors = (batch.crop.raw, batch.crop.valid, batch.crop.targets)
            size = sum(t.nbytes for t in tensors if t is not None)
            if size <= self._val_bytes_left:
                self._val_cache[index] = batch
                self._val_bytes_left -= size
        return batch.normalized()

    def validation_group(self, group, *, sanity=False):
        indices = self.val_set.validation_indices(group)
        world = self.trainer.world_size
        if sanity:
            indices = indices[:world]
        views = [
            (view, self._validation_crop(indices[view]))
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
