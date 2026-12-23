"""Lazy, raw-only HDF5 batches. Each batch shares a physical sampling grid."""

import json
from itertools import combinations, product
from pathlib import Path

import h5py
import numpy as np
import torch
from einops import rearrange
from torch.utils.data import Dataset

from ..transforms import degraded_spacing, native_shape, validate_grid
from .sections import section_validity, severely_damaged

_FLIP_AXES = tuple(axes for n in range(4) for axes in combinations(range(3), n))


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


def _crop(raw, shape, rng, exclude_z, *, low=None, training=False):
    starts, before, after, skip = _crop_limits(raw, shape, exclude_z)
    # Some sources have large damaged areas. Keep retrying within the selected split.
    for _ in range(64 if training and low is not None else 16):
        z = rng.integers(before + after)
        if z >= before:
            z += skip
        origin = (z, *rng.integers(starts[1:]))
        patch = raw[tuple(slice(i, i + n) for i, n in zip(origin, shape, strict=True))]
        if np.count_nonzero(patch) <= 0.7 * patch.size or patch.std() <= 2:
            continue
        if low is None:
            return patch
        valid = section_validity(patch, low)
        if training and severely_damaged(valid):
            continue
        if valid is None or valid.any():
            return patch, valid
    raise ValueError(f"No usable nonblank tissue found in {raw.file.filename}")


def _orient_crops(crops, spacing, observed, rng):
    """Shuffle distinct flips and quarter-turns while keeping one physical grid per batch."""
    order = rng.permutation(3)
    spacing = tuple(spacing[i] for i in order)
    observed = tuple(observed[i] for i in order)

    # Only equal-pitch axes can swap independently across crops in the same batch.
    planes = [(i, j) for i, j in combinations(range(3), 2) if spacing[i] == spacing[j]]
    turns = [None]
    if planes:
        turns.append(planes[rng.integers(len(planes))])
    variants = list(product(turns, _FLIP_AXES))

    def orient(volume, plane, flips):
        view = volume.transpose(order)
        if plane is not None:
            view = np.rot90(view, axes=plane)
        return np.flip(view, axis=flips)

    views = []
    for i, crop in enumerate(crops):
        slot = i % len(variants)
        if slot == 0:
            rng.shuffle(variants)
        plane, flips = variants[slot]
        if isinstance(crop, tuple):
            image, valid = crop
            views.append(
                (
                    orient(image, plane, flips),
                    None if valid is None else orient(valid, plane, flips),
                )
            )
        else:
            views.append(orient(crop, plane, flips))
    return views, spacing, observed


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

    # Old trainer processes can still spawn workers with the four-field dataset.
    with_mask = False

    def __init__(self, cfg, training, *, with_mask=False):
        validate_grid(cfg["crop"])
        self.training = training
        self.with_mask = with_mask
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
        low = entry["bounds"][0] if self.with_mask else None
        with h5py.File(path, "r") as f:
            raw = f["main"]
            samples = [
                _crop(raw, size, rng, exclude_z, low=low, training=self.training)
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

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, int(self.training), index])
        n = len(self.groups)
        group = rng.integers(n) if self.training else index % n
        name, spec, files = self.groups[group]
        path = files[rng.integers(len(files)) if self.training else (index // n) % len(files)]
        samples, entry = self._samples(spec, path, rng, self.batch)
        spacing = entry["spacing"]
        observed = degraded_spacing(spacing, rng, self.training)
        if self.training:
            samples, spacing, observed = _orient_crops(samples, spacing, observed, rng)
        valid = None
        if self.with_mask:
            samples, masks = zip(*samples, strict=True)
            if any(m is not None for m in masks):
                masks = [
                    np.ones_like(x, dtype=bool) if m is None else m
                    for x, m in zip(samples, masks, strict=True)
                ]
                valid = rearrange(torch.from_numpy(np.stack(masks)), "b z y x -> b 1 z y x")
        lo, hi = entry["bounds"]
        x = torch.from_numpy(np.stack(samples)).float().sub_(lo).div_(hi - lo).clamp_(0, 1)
        batch = name, rearrange(x, "batch z y x -> batch 1 z y x"), spacing, observed
        return (*batch, valid) if self.with_mask else batch
