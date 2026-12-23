"""Simulate coarse EM observations using measured voxel spacings."""

import torch

from .fine_grid import FINE, native_shape, resample

DEGRADATIONS = (
    (8, 8, 8),
    (16, 16, 16),
    (30, 4, 4),
    (30, 6, 6),
    (30, 8, 8),
    (40, 4, 4),
    (40, 8, 8),
)


def degraded_spacing(spacing, rng, training):
    if spacing == FINE:
        return DEGRADATIONS[rng.integers(len(DEGRADATIONS))]
    if training and rng.random() < 0.25:
        return spacing  # also train with the acquisition geometry used at inference
    coarse = list(spacing)
    fine_axes = [i for i, s in enumerate(spacing) if s < max(spacing)]
    if fine_axes:
        coarse[rng.choice(fine_axes)] = max(spacing)
    else:
        coarse[0] *= 2
    return tuple(coarse)


def coarse_observation(raw, spacing, observed, side, generator=None):
    """The measurements available to the reconstructor, before interpolation."""
    coarse = resample(raw, spacing, observed, native_shape(side, observed))
    if generator is not None:
        sigma = torch.rand(len(raw), 1, 1, 1, 1, device=raw.device, generator=generator) * 0.03
        noise = torch.randn(coarse.shape, device=raw.device, generator=generator)
        coarse = (coarse + sigma * noise).clamp(0, 1)
    return coarse


def observation(raw, spacing, observed, side, generator=None):
    coarse = coarse_observation(raw, spacing, observed, side, generator)
    return resample(coarse, observed, FINE, (side,) * 3)
