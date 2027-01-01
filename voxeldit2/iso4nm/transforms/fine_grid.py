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


def grid_position(length, pitch):
    """Snap only roundoff at a shared cell edge, e.g. 100 × 4.4 nm / 4 nm."""
    position = length / pitch
    edge = round(position)
    return float(edge) if abs(position - edge) <= 4 * math.ulp(position) else position


def grid_shape(shape, src, dst, *, cover=True):
    rounding = math.ceil if cover else math.floor
    return tuple(rounding(grid_position(n * a, b)) for n, a, b in zip(shape, src, dst, strict=True))


def native_shape(side, spacing, *, cover=True):
    """Read intersecting cells; supervise only cells fully inside the fine cube."""
    return grid_shape((side,) * 3, FINE, spacing, cover=cover)


def _averages(m, a, n, b, start, device):
    """Rows of the physical fine-to-coarse measurement operator."""
    # Ordered positive-width cells overlap iff the first and last do; no GPU sync needed.
    if start <= -b or n - 1 >= grid_position(m * a - start, b):
        raise ValueError("Measurement cell has no overlap with the source grid")
    # Compute edges in the same precision for the lift and the forward projection.
    right = a * torch.arange(1, m + 1, device=device, dtype=torch.float64)
    left = start + b * torch.arange(n, device=device, dtype=torch.float64)[:, None]
    overlap = torch.minimum(left + b, right) - torch.maximum(left, right - a)
    weights = overlap.clamp_min(0)
    return weights / weights.sum(1, keepdim=True)


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _fractional_lift(side, fine, cells, pitch, start, device, dtype):
    # Do not force a partial edge cell to explain its entire native measurement.
    weights = _averages(side, fine, cells, pitch, start, device)
    coverage = weights.sum(0)
    if not (coverage > 0).all():
        raise ValueError("Fine cell has no overlap with the measurements")
    prior = weights.T / coverage[:, None]
    first = max(0, math.ceil(grid_position(-start, pitch)))
    full = slice(first, math.floor(grid_position(side * fine - start, pitch)))
    a = weights[full]
    residual = torch.eye(cells, dtype=a.dtype, device=a.device)[full] - a @ prior
    return (prior + a.T @ torch.linalg.solve(a @ a.T, residual)).to(dtype)


def clean_lift(raw, spacing, side):
    """Construct the flow endpoint whose cell averages recover the native measurements.

    This is a path coordinate, not an image target. A shared cell between two
    saturated bins can require signed coefficients; clipping here would bias the means.
    """
    if raw.shape[-3:] != native_shape(side, spacing):
        raise ValueError("Native crop must cover the requested fine grid")
    return _lift(raw, spacing, (side,) * 3, (0, 0, 0))


def _apply_axis(x, weights, axis):
    # The measurement and its inverse must use the same weights under Lightning AMP.
    with torch.autocast(x.device.type, enabled=False):
        return F.linear(x.movedim(axis, -1), weights).movedim(-1, axis)


def _lift(raw, spacing, shape, offset):
    x = raw
    repeats = []
    axes = zip(spacing, FINE, shape, offset, strict=True)
    for axis, (pitch, fine, side, start) in enumerate(axes, -3):
        if start == 0 and pitch % fine == 0:
            repeats.append(min(side, int(pitch / fine)))
        else:
            lift = _fractional_lift(side, fine, x.size(axis), pitch, start, x.device, x.dtype)
            x = _apply_axis(x, lift, axis)
            repeats.append(1)
    # Lift fractional axes first so integer replication needs just one allocation.
    dz, dy, dx = repeats
    if max(repeats) > 1:
        x = repeat(x, "... z y x -> ... (z dz) (y dy) (x dx)", dz=dz, dy=dy, dx=dx)
    depth, height, width = shape
    return x[..., :depth, :height, :width]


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
        x = _apply_axis(x, weights, axis)
    return x


def measured(pred, raw, spacing):
    d, h, w = native_shape(pred.size(-1), spacing, cover=False)
    return resample(pred, FINE, spacing, (d, h, w)), raw[..., :d, :h, :w]


def grid_validity(valid, src, dst, shape):
    """Require every physically overlapping cell, not the neighbours of an interpolated centre."""
    if valid is None:
        return None
    if tuple(dst) != FINE:
        return resample((~valid).float(), src, dst, shape) == 0

    # Only complete native measurements participate in fine-grid supervision.
    cells = grid_shape(shape, dst, src, cover=False)
    covered = grid_shape(cells, src, dst, cover=False)
    if not all(covered):
        return valid.new_zeros((*valid.shape[:-3], *shape))
    z, y, x = cells
    keep = valid[..., :z, :y, :x]
    repeats = [1, 1, 1]
    for axis, (m, pitch, n, fine) in enumerate(zip(cells, src, covered, dst, strict=True), -3):
        if pitch % fine == 0:
            repeats[axis] = int(pitch / fine)
        else:
            weights = _averages(m, pitch, n, fine, 0, valid.device)
            keep = _apply_axis((~keep).float(), weights.float(), axis) == 0
    if max(repeats) > 1:
        dz, dy, dx = repeats
        keep = repeat(keep, "... z y x -> ... (z dz) (y dy) (x dx)", dz=dz, dy=dy, dx=dx)
    if covered != tuple(shape):
        dz, dy, dx = (n - m for n, m in zip(shape, covered, strict=True))
        keep = F.pad(keep, (0, dx, 0, dy, 0, dz), value=False)
    return keep


def target_validity(raw, valid):
    """Exclude black native targets even when the section detector missed a narrow gap."""
    keep = raw > 0
    return keep if valid is None else keep & valid


def ssim_windows(valid):
    """Reject every 3³ window touching a hole, including reflected border windows."""
    if min(valid.shape[-3:]) < 2:
        raise ValueError("A reflected SSIM window needs two native cells per axis")
    return F.max_pool3d((~valid).float(), 3, stride=1, padding=1) == 0


def valid_mean(values, valid):
    if valid is None:
        return values.mean()
    # The native input can include a partial last cell that measured() excluded.
    d, h, w = values.shape[-3:]
    mask = valid[..., :d, :h, :w]
    return (values * mask).sum() / mask.sum().clamp_min(1)


def measurement_error(pred, samples, spacing, valid=None, offset=(0, 0, 0)):
    projected = resample(pred, FINE, spacing, samples.shape[-3:], offset)
    error = samples - projected
    if valid is None:
        return error
    if valid.shape != samples.shape or valid.dtype != torch.bool:
        raise ValueError("Validity must be a boolean mask matching the measurements")
    return error.masked_fill(~valid, 0)


def smooth_residuals(pred, samples, spacing, offset=(0, 0, 0), *, valid=None):
    """Three interpolated measurement residuals, before the final cell-average constraint."""
    # The inverse resampling grid starts at the fine corner relative to the measured one.
    inverse = tuple(-x for x in offset)
    shape = pred.shape[-3:]
    excluded = None
    if valid is not None:
        excluded = resample((~valid).float(), spacing, FINE, shape, inverse) > 0
    for _ in range(3):
        error = measurement_error(pred, samples, spacing, valid, offset)
        update = resample(error, spacing, FINE, shape, inverse)
        if excluded is not None:
            update = update.masked_fill(excluded, 0)
        pred = (pred + update).clamp_(0, 1)
    return pred


def match_measurements(pred, samples, spacing, offset=(0, 0, 0), *, valid=None):
    """Correct only the observed cell averages, then bound the displayed intensities.

    ``offset`` is the first measured cell edge relative to the fine region, in nm.
    Clipping can leave a small residual at saturated or fractional cells.
    """
    if pred.shape[:-3] != samples.shape[:-3]:
        raise ValueError("Prediction and measurements must have matching batch and channel axes")
    axes = zip(pred.shape[-3:], samples.shape[-3:], FINE, spacing, offset, strict=True)
    for side, cells, fine, pitch, start in axes:
        # The final fine cell may extend past the acquisition by less than one voxel.
        if not (
            pitch >= fine
            and -pitch < start <= 0
            and side - 1 < grid_position(start + cells * pitch, fine)
            and cells - 1 < grid_position(side * fine - start, pitch)
        ):
            raise ValueError("Measurements must span the fine region without extra cells")
    error = measurement_error(pred, samples, spacing, valid, offset)
    correction = _lift(error, spacing, pred.shape[-3:], offset)
    return (pred + correction).clamp(0, 1)
