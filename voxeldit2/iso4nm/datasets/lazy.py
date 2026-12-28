"""Lazy, raw-only HDF5 batches. Each batch shares a physical sampling grid."""

import json
from collections.abc import Sequence
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
import torch
from einops import rearrange
from torch.utils.data import Dataset

from ..transforms import degraded_spacing, native_shape, validate_grid
from .sections import screen_crop

_FLIP_AXES = tuple(axes for n in range(4) for axes in combinations(range(3), n))


class CropBatch(NamedTuple):
    name: str
    raw: torch.Tensor
    spacing: Sequence[float]
    observed: Sequence[float]
    valid: torch.Tensor | None
    section_axes: Sequence[int]


class Candidates(NamedTuple):
    """Native, unfiltered reads plus the exact continuation point for retries."""

    group: int
    path: Path
    rng: np.random.Generator
    images: list[torch.Tensor]


def normalize(pixels, bounds):
    """Apply per-volume calibration to native uint8 samples without modifying them."""
    low, high = bounds
    raw = pixels.to(dtype=torch.float32, copy=True).sub_(low)
    # A device scalar keeps CUDA from rounding a reciprocal before the divide.
    return raw.div_(raw.new_full((), high - low)).clamp_(0, 1)


class ByteBatch(NamedTuple):
    """Keep queued and cached crops in uint8 until Lightning needs the FP32 batch."""

    crop: CropBatch
    bounds: tuple[float, float]

    def normalized(self):
        return self.crop._replace(raw=normalize(self.crop.raw, self.bounds))


def raw_spacing(raw, configured=None):
    if not raw.attrs.get("complete", True):
        raise ValueError(f"{raw.file.filename}: incomplete reconstruction")
    if raw.ndim != 3 or min(raw.shape) < 1 or raw.dtype != np.uint8:
        raise ValueError(f"{raw.file.filename}: expected a uint8 main[Z,Y,X] image")
    spacing = configured
    for key in ("resolution_zyx_nm", "voxel_size_nm_zyx"):
        if key in raw.attrs:
            if spacing is not None and not np.array_equal(raw.attrs[key], spacing):
                raise ValueError(f"{raw.file.filename}: {key} conflicts with supplied spacing")
            spacing = raw.attrs[key]
    if np.shape(spacing) != (3,) or not np.isfinite(spacing).all() or min(spacing) < 4:
        raise ValueError("Supply three ZYX pitches in nm, each at least 4")
    return tuple(map(float, spacing))


def intensity_range(path):
    sidecar = Path(f"{path}.norm.json")
    if not sidecar.exists():
        return 0.0, 255.0
    bounds = json.loads(sidecar.read_text())
    lo, hi = float(bounds["min"]), float(bounds["max"])
    if not 0 <= lo < hi <= 255:
        raise ValueError(f"Invalid intensity range in {sidecar}")
    return lo, hi


def _crop_limits(raw, shape, exclude_z):
    starts = np.subtract(raw.shape, shape) + 1
    if min(starts) < 1:
        raise ValueError(f"{raw.file.filename} is too small for {shape}")
    # A crop must finish before the holdout or start after it.
    before, after, skip = starts[0], 0, 0
    if exclude_z:
        lo, hi = exclude_z
        if not 0 <= lo < hi <= raw.shape[0]:
            raise ValueError(f"Invalid z holdout {exclude_z} for {raw.file.filename}")
        before = max(0, lo - shape[0] + 1)
        after = max(0, starts[0] - hi)
        skip = hi - before
        if not before + after:
            raise ValueError("No training crop remains outside the validation region")
    return starts, before, after, skip


def _draw(raw, shape, rng, exclude_z):
    starts, before, after, skip = _crop_limits(raw, shape, exclude_z)
    z = rng.integers(before + after)
    if z >= before:
        z += skip
    origin = (z, *rng.integers(starts[1:]))
    return raw[tuple(slice(i, i + n) for i, n in zip(origin, shape, strict=True))]


def _select(draw, low, validation_shape, source):
    # Some sources have large damaged areas. Keep retrying within the selected split.
    for _ in range(64 if validation_shape is None else 16):
        patch = draw()
        accept, valid = screen_crop(patch, low, validation_shape)
        if accept:
            return patch, valid
    requirement = "" if validation_shape is None else " with a valid SSIM window"
    raise ValueError(f"No usable nonblank tissue{requirement} found in {source}")


def _crop(raw, shape, rng, exclude_z, *, low, validation_shape=None):
    source = raw.file.filename if isinstance(raw, h5py.Dataset) else "volume"
    return _select(lambda: _draw(raw, shape, rng, exclude_z), low, validation_shape, source)


def _orient_crops(crops, spacing, observed, rng):
    """Shuffle distinct flips and quarter-turns while keeping one physical grid per batch."""
    order = rng.permutation(3).tolist()
    spacing = tuple(spacing[i] for i in order)
    observed = tuple(observed[i] for i in order)

    # Only equal-pitch axes can swap independently across crops in the same batch.
    planes = [(i, j) for i, j in combinations(range(3), 2) if spacing[i] == spacing[j]]
    turns = [None]
    if planes:
        turns.append(planes[rng.integers(len(planes))])
    variants = list(product(turns, _FLIP_AXES))

    def orient(volume, axes, flips):
        if torch.is_tensor(volume):
            view = volume.permute(axes)
            return view.flip(flips) if flips else view
        return np.flip(volume.transpose(axes), axis=flips)

    views, section_axes = [], []
    for i, (image, valid) in enumerate(crops):
        slot = i % len(variants)
        if slot == 0:
            rng.shuffle(variants)
        plane, flips = variants[slot]
        axes = order.copy()
        if plane is not None:
            # A quarter-turn swaps axes and toggles one flip. Materialize at most one flip.
            a, b = plane
            axes[a], axes[b] = axes[b], axes[a]
            flips = tuple(set(flips) ^ {a})
        mask = None if valid is None else orient(valid, axes, flips)
        views.append((orient(image, axes, flips), mask))
        section_axes.append(axes.index(0))
    return views, spacing, observed, tuple(section_axes)


def _stack(volumes):
    if torch.is_tensor(volumes[0]):
        batch = volumes[0][None] if len(volumes) == 1 else torch.stack(volumes)
    else:
        batch = torch.from_numpy(np.stack(volumes))
    return rearrange(batch, "b z y x -> b 1 z y x")


def _files(root, patterns):
    files = set()
    for pattern in patterns:
        matches = set(root.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No input matches {root / pattern}")
        files.update(matches)
    return files


class Crops(Dataset):
    """Index by global batch number so worker count and restart do not change the crops."""

    def __init__(self, cfg, training):
        validate_grid(cfg["crop"])
        self.training = training
        self.batch = cfg["batch_size"] if training else 1
        self.side = cfg["crop"]
        self.seed = cfg["seed"]
        self.root = Path(cfg["data_root"]).expanduser()
        self.manifest = {}
        self.groups = []
        identities = {True: {}, False: {}}
        for name, spec in cfg["datasets"].items():
            root = self.root / name
            val = _files(root, spec["val"])
            train = _files(root, spec["train"]) - val
            if not train or not val:
                raise FileNotFoundError(f"Need disjoint training and validation images in {root}")
            # Wildcards can match validation paths. After subtraction, reject aliases
            # (including hard links) even when they appear under different groups.
            for is_train, paths in ((True, train), (False, val)):
                for path in paths:
                    stat = path.stat()
                    key = stat.st_dev, stat.st_ino
                    other = identities[not is_train].get(key)
                    if other is not None:
                        raise ValueError(
                            f"Training and validation share one file: {path} and {other}"
                        )
                    identities[is_train][key] = path
            files = sorted(train if training else val)
            for path in files:
                with h5py.File(path, "r") as f:
                    raw = f["main"]
                    spacing = raw_spacing(raw, spec["spacing"])
                    covered = native_shape(self.side, spacing, cover=False)
                    if min(covered) < (1 if training else 2):
                        raise ValueError(
                            f"{path}: crop={self.side} too small for {spacing}; "
                            "validation SSIM requires two native cells per axis"
                        )
                    _crop_limits(
                        raw,
                        native_shape(self.side, spacing),
                        spec.get("exclude_z") if training else None,
                    )
                    self.manifest[str(path.relative_to(self.root))] = {
                        "shape": raw.shape,
                        "spacing": spacing,
                        "bounds": intensity_range(path),
                    }
            self.groups.append((name, spec, files))
        if not self.groups:
            raise ValueError("At least one dataset is required")

    def validation_indices(self, group):
        views = max(8, len(self.groups[group][2]))
        return range(group, views * len(self.groups), len(self.groups))

    def _samples(self, spec, path, rng, count):
        entry = self.manifest[str(path.relative_to(self.root))]
        size = native_shape(self.side, entry["spacing"])
        exclude_z = spec.get("exclude_z") if self.training else None
        covered = None if self.training else native_shape(self.side, entry["spacing"], cover=False)
        with h5py.File(path, "r") as f:
            raw = f["main"]
            samples = [
                _crop(raw, size, rng, exclude_z, low=entry["bounds"][0], validation_shape=covered)
                for _ in range(count)
            ]
        return samples, entry

    def check_crops(self):
        """Probe every training source and replay the exact fixed validation views."""
        rng = np.random.default_rng(self.seed)
        for group, (_, spec, files) in enumerate(self.groups):
            if self.training:
                for path in files:
                    self._samples(spec, path, rng, 1)
            else:
                for index in self.validation_indices(group):
                    self[index]

    def _source(self, index):
        rng = np.random.default_rng([self.seed, int(self.training), index])
        n = len(self.groups)
        group = int(rng.integers(n)) if self.training else index % n
        files = self.groups[group][2]
        path = files[rng.integers(len(files)) if self.training else (index // n) % len(files)]
        return group, path, rng

    def __getitem__(self, index):
        group, path, rng = self._source(index)
        name, spec, _ = self.groups[group]
        samples, entry = self._samples(spec, path, rng, self.batch)
        return self._assemble(name, samples, entry, rng).normalized()

    def read_candidates(self, index):
        """Workers only decode native uint8 data. Do not initialize CUDA in a worker."""
        group, path, rng = self._source(index)
        entry = self.manifest[str(path.relative_to(self.root))]
        shape = native_shape(self.side, entry["spacing"])
        exclude = self.groups[group][1].get("exclude_z") if self.training else None
        with h5py.File(path, "r") as f:
            raw = f["main"]
            images = [torch.from_numpy(_draw(raw, shape, rng, exclude)) for _ in range(self.batch)]
        return Candidates(group, path, rng, images)

    def prepare(self, candidates, device):
        """Consume proposals in draw order, continuing the same RNG only for rejected crops."""
        group, path, rng, images = candidates
        name, spec, _ = self.groups[group]
        entry = self.manifest[str(path.relative_to(self.root))]
        covered = None if self.training else native_shape(self.side, entry["spacing"], cover=False)
        exclude = spec.get("exclude_z") if self.training else None
        pending = iter(images)

        def draw():
            pixels = next(pending, None)
            if pixels is None:
                with h5py.File(path, "r") as f:
                    pixels = torch.from_numpy(_draw(f["main"], images[0].shape, rng, exclude))
            return pixels.to(device, non_blocking=True)

        samples = [_select(draw, entry["bounds"][0], covered, path) for _ in range(self.batch)]
        return self._assemble(name, samples, entry, rng)

    def _assemble(self, name, samples, entry, rng):
        spacing = entry["spacing"]
        observed = degraded_spacing(spacing, rng, self.training)
        if self.training:
            samples, spacing, observed, section_axes = _orient_crops(
                samples, spacing, observed, rng
            )
        else:
            section_axes = (0,)
        images, masks = zip(*samples, strict=True)
        valid = None
        template = next((m for m in masks if m is not None), None)
        if template is not None:
            ones = torch.ones_like if torch.is_tensor(template) else np.ones_like
            valid = _stack([ones(template) if m is None else m for m in masks])
        crop = CropBatch(name, _stack(images), spacing, observed, valid, section_axes)
        return ByteBatch(crop, entry["bounds"])
