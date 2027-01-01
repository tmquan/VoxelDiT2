"""Translations of the fine grid, in ZYX voxels relative to the original crop."""

import random

import torch
import torch.nn.functional as F


def random_shift(patch, seed):
    # Independent of the generators for degradation, time, dropout and the next batch.
    rng = random.Random(seed)
    return tuple(rng.choice((-1, 1)) * rng.randrange(1, patch) for _ in range(3))


def overlap_slices(origin):
    """Indices of the same physical voxels in the original and shifted windows."""
    original = tuple(slice(max(d, 0), d if d < 0 else None) for d in origin)
    shifted = tuple(slice(max(-d, 0), -d if d > 0 else None) for d in origin)
    return (Ellipsis, *original), (Ellipsis, *shifted)


def shifted_crop(x, origin):
    """Replicate missing context for a fixed-size input. Never count the padding as overlap."""
    if any(abs(d) >= n for d, n in zip(origin, x.shape[-3:], strict=True)):
        raise ValueError("Shift leaves no overlapping voxels")
    original, _ = overlap_slices(origin)
    pad = tuple(v for d in reversed(origin) for v in (max(-d, 0), max(d, 0)))
    return F.pad(x[original], pad, mode="replicate")


def shift_errors(pred, reference, origin, valid):
    """Per-channel MAE and support indicator for one aligned probe, ready for rank reduction."""
    original, shifted = overlap_slices(origin)
    mask = valid[original]
    error = (pred[original] - reference[shifted]).abs()
    dims = (0, 2, 3, 4)
    counts = mask.sum(dims)
    means = (error * mask).sum(dims) / counts.clamp_min(1)
    return torch.stack((means, (counts > 0).float()))
