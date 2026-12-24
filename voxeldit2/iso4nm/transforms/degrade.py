"""Simulate coarse EM observations using measured voxel spacings."""

import torch

from .fine_grid import FINE, grid_validity, native_shape, resample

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


def _shared_axis(axes, batch):
    """Only a per-crop quarter-turn involving the acquisition axis can split a batch."""
    if isinstance(axes, int):
        return axes
    if len(axes) != batch:
        raise ValueError("Expected one section axis per crop")
    return axes[0] if len(set(axes)) == 1 else None


def fill_sections(samples, valid, axis=0):
    """Seed holes from adjacent valid sections, never turning estimates into measurements."""
    if valid is None:
        return samples
    shared = _shared_axis(axis, len(samples))
    if shared is None:
        return torch.stack(
            [fill_sections(x, mask, a) for x, mask, a in zip(samples, valid, axis, strict=True)]
        )
    x = samples.movedim(shared - 3, 0)
    mask = valid.movedim(shared - 3, 0)
    known = x.masked_fill(~mask, 0)
    total = torch.zeros_like(x)
    count = torch.zeros_like(x)
    total[1:] = known[:-1]
    total[:-1] += known[1:]
    count[1:] = mask[:-1]
    count[:-1] += mask[1:]
    # A long gap with neither neighbour available has no trusted intensity.
    fill = torch.where(count > 0, total / count.clamp_min(1), 0.5)
    return torch.where(mask, x, fill).movedim(0, shared - 3)


def observed_samples(raw, spacing, observed, side, valid, generator=None, *, section_axes=0):
    """Fill missing bins on the observation grid, without using hidden native detail."""
    samples = coarse_observation(raw, spacing, observed, side, generator)
    mask = grid_validity(valid, spacing, observed, samples.shape[-3:])
    return fill_sections(samples, mask, section_axes), mask


def drop_sections(samples, valid, axis, probability, generator):
    """Remove one intact interior observation per selected crop. Return -1 if none was dropped."""
    batch, device = len(samples), samples.device
    shared = _shared_axis(axis, batch)
    if not probability or (shared is not None and samples.size(shared - 3) < 3):
        return samples, torch.full((batch,), -1, device=device, dtype=torch.long)
    if shared is None:
        results = []
        for i, a in enumerate(axis):
            mask = None if valid is None else valid[i : i + 1]
            results.append(drop_sections(samples[i : i + 1], mask, a, probability, generator))
        filled, indices = zip(*results, strict=True)
        return torch.cat(filled), torch.cat(indices)
    planes = samples.movedim(shared - 3, 1)
    depth = planes.size(1)
    choice = torch.rand(batch, depth - 2, device=device, generator=generator)
    if valid is not None:
        clean = valid.movedim(shared - 3, 1).flatten(2).all(-1)
        choice.masked_fill_(~(clean[:, :-2] & clean[:, 1:-1] & clean[:, 2:]), -1)
    score, index = choice.max(1)
    index += 1
    selected = (score >= 0) & (torch.rand(batch, device=device, generator=generator) < probability)
    rows = torch.arange(batch, device=device)
    fill = (planes[rows, index - 1] + planes[rows, index + 1]) * 0.5
    # resample() can return an alias of the target on an unchanged grid.
    result = planes.clone()
    result[rows, index] = torch.where(selected[:, None, None, None], fill, planes[rows, index])
    return result.movedim(1, shared - 3), index.masked_fill(~selected, -1)
