"""Cell-edge origins in nanometres; the last three axes are always Z, Y, X."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

FINE = (4, 4, 4)
GRID_SIDES = (240, 480)


def validate_grid(side):
    if type(side) is not int or side not in GRID_SIDES:
        raise ValueError(f"Isotropic crop must be 240 or 480 voxels per side, got {side}")


def native_shape(side, spacing, *, cover=True):
    """Read intersecting cells; supervise only cells fully inside the fine cube."""
    rounding = math.ceil if cover else math.floor
    return tuple(rounding(side * h / s) for h, s in zip(FINE, spacing, strict=True))


def _averages(m, a, n, b, start, device):
    """Rows of the physical fine-to-coarse measurement operator."""
    # Compute edges in the same precision for the lift and the forward projection.
    right = a * torch.arange(1, m + 1, device=device, dtype=torch.float64)
    left = start + b * torch.arange(n, device=device, dtype=torch.float64)[:, None]
    overlap = torch.minimum(left + b, right) - torch.maximum(left, right - a)
    weights = overlap.clamp_min(0)
    return weights / weights.sum(1, keepdim=True)


@lru_cache(maxsize=16)
def _fractional_lift(side, fine, cells, pitch):
    # Start with overlap interpolation and correct only fully measured rows.
    # Forcing the last partial cell to match its entire bin can amplify the edge.
    weights = _averages(side, fine, cells, pitch, 0, "cpu")
    prior = weights.T / weights.sum(0)[:, None]
    a = weights[: math.floor(side * fine / pitch)]
    residual = torch.eye(cells, dtype=a.dtype, device=a.device)[: len(a)] - a @ prior
    return prior + a.T @ torch.linalg.solve(a @ a.T, residual)


def clean_lift(raw, spacing, side):
    """Construct the flow endpoint whose cell averages recover the native measurements.

    This is a path coordinate, not an image target. A shared cell between two
    saturated bins can require signed coefficients; clipping here would bias the means.
    """
    if raw.shape[-3:] != native_shape(side, spacing):
        raise ValueError("Native crop must cover the requested fine grid")
    x = raw
    repeats = []
    for axis, (pitch, fine) in enumerate(zip(spacing, FINE, strict=True), -3):
        if pitch % fine == 0:
            repeats.append(min(side, int(pitch / fine)))
        else:
            lift = _fractional_lift(side, fine, x.size(axis), pitch).to(x)
            x = F.linear(x.movedim(axis, -1), lift).movedim(-1, axis)
            repeats.append(1)
    # Lift fractional axes first so integer replication needs just one allocation.
    dz, dy, dx = repeats
    if max(repeats) > 1:
        x = repeat(x, "... z y x -> ... (z dz) (y dy) (x dx)", dz=dz, dy=dy, dx=dx)
    return x[..., :side, :side, :side]


def resample(x, src, dst, shape, offset=(0, 0, 0)):
    """Separable cell averages on reduction, centre-linear on enlargement.

    ``offset`` is the destination's lower corner relative to the source. Using
    actual pitches instead of a shape ratio keeps 30/4 and 6/4 aligned across tiles.
    """
    axes = tuple(zip(x.shape[-3:], src, dst, shape, offset, strict=True))
    if any(min(m, a, b, n) <= 0 for m, a, b, n, _ in axes):
        raise ValueError("Empty grid or nonpositive voxel spacing")
    # Pool only whole, aligned cells. Shifted or partial cells need physical weights.
    aligned = all(start == 0 and b % a == 0 and m == n * (b // a) for m, a, b, n, start in axes)
    if aligned and x.dtype in (torch.float32, torch.float64):
        block = tuple(int(b / a) for _, a, b, _, _ in axes)
        if block == (1, 1, 1):
            return x
        channels = rearrange(x, "... z y x -> (...) z y x")
        return F.avg_pool3d(channels, block).reshape(*x.shape[:-3], *shape)

    for axis, (m, a, b, n, start) in enumerate(axes, -3):
        if a == b and start == 0 and m == n:
            continue
        if b > a:
            weights = _averages(m, a, n, b, start, x.device).to(x.dtype)
        else:
            i = torch.arange(m, device=x.device, dtype=torch.float64)
            left = start + b * torch.arange(n, device=x.device, dtype=torch.float64)[:, None]
            centre = ((left + b / 2) / a - 0.5).clamp(0, m - 1)
            weights = (1 - (centre - i).abs()).clamp_min(0).to(x.dtype)
        x = F.linear(x.movedim(axis, -1), weights).movedim(-1, axis)
    return x


def measured(pred, raw, spacing):
    d, h, w = native_shape(pred.size(-1), spacing, cover=False)
    return resample(pred, FINE, spacing, (d, h, w)), raw[..., :d, :h, :w]
