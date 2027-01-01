"""Screen native uint8 crops and find coherent defects before augmentation or clipping."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..transforms import ssim_windows


def _count_5x5(mask):
    """Count true pixels in each XY window. Even a full window fits in a byte."""
    height, width = mask.shape
    padded = np.pad(mask.astype(np.uint8), 2)
    rows = sum(padded[:, i : i + width] for i in range(5))
    return sum(rows[i : i + height] for i in range(5))


def _defects(raw, low):
    # Match normalize()'s FP32 subtraction even just below a byte boundary.
    low = np.float32(low)
    dark = raw <= math.floor(low)
    if low == 0 and len(raw) > 1:
        # Without a calibrated black level, also catch dim, nonzero section dropouts.
        dark[1:] |= raw[1:] < raw[:-1] // 3
        dark[:-1] |= raw[:-1] < raw[1:] // 3

    if torch.is_tensor(raw):
        density = F.avg_pool2d(dark.float(), 5, stride=1, padding=2, count_include_pad=False)
        # Any dense neighbour qualifies. Avoid max pooling's full-volume index buffer.
        nearby = F.avg_pool2d(density.ge_(0.8), 5, stride=1, padding=2)
        return dark & (nearby > 0)

    if not dark.any():
        return dark
    # Require 80% of the in-bounds pixels, working one section at a time.
    threshold = 4 * _count_5x5(np.ones_like(dark[0]))
    for plane in dark:
        if not plane.any():
            continue
        dense = 5 * _count_5x5(plane) >= threshold
        if dense.any():
            plane &= _count_5x5(dense) > 0
        else:
            plane.fill(False)
    return dark


def section_validity(raw, low):
    """Return a ZYX validity mask, or None for a clean crop. Never threshold normalized EM."""
    if torch.is_tensor(raw) and raw.device.type == "cpu":
        invalid = torch.from_numpy(_defects(raw.numpy(), low))
    else:
        invalid = _defects(raw, low)
    return ~invalid if invalid.any() else None


def severely_damaged(valid):
    """Reject a large hole in one section even if the rest of the cube is healthy."""
    if valid is None:
        return False
    area = valid.shape[1] * valid.shape[2]
    counts = valid.sum((1, 2))
    # Integer comparisons keep the 75% section and 95% crop cutoffs exact.
    return (4 * counts.min() < 3 * area) | (20 * counts.sum() < 19 * area * len(valid))


def scorable(raw, low, valid, covered):
    """A valid SSIM window also guarantees nonempty MAE and PSNR support."""
    z, y, x = covered
    keep = raw[:z, :y, :x] > math.floor(np.float32(low))
    if valid is not None:
        keep &= valid[:z, :y, :x]
    # Avoid full-volume CPU pooling when the first reflected window is valid.
    if not torch.is_tensor(keep) and keep[:2, :2, :2].all():
        return True
    return ssim_windows(torch.as_tensor(keep)[None, None]).any()


def _has_contrast(raw):
    """Test population variance > 4 without rounding borderline crops up."""
    if not torch.is_tensor(raw):
        # A subset's sum of squared deviations is a lower bound on the full sum.
        sample = raw[::16]
        return sample.var() * sample.size > 4 * raw.size or raw.std() > 2

    n = raw.numel()
    x = raw.int()
    # Center before squaring the sum so a 480³ crop cannot overflow int64.
    x.sub_(x.sum() // n)
    correction = x.sum().square() // n
    return x.square_().sum() > 4 * n + correction


def screen_crop(raw, low, covered):
    """Training rejects severe damage; validation needs a scorable fully covered region."""
    minimum = 7 * math.prod(raw.shape) // 10
    if torch.is_tensor(raw):
        # Return both decisions together, without copying any voxel data back to the host.
        tissue = (raw.count_nonzero() > minimum) & _has_contrast(raw)
        valid = _defects(raw, low).logical_not_()
        usable = ~severely_damaged(valid) if covered is None else scorable(raw, low, valid, covered)
        accept, clean = torch.stack((tissue & usable, valid.all())).tolist()
        return accept, valid if accept and not clean else None

    if np.count_nonzero(raw) <= minimum or not _has_contrast(raw):
        return False, None
    valid = section_validity(raw, low)
    accept = not severely_damaged(valid) if covered is None else scorable(raw, low, valid, covered)
    return accept, valid if accept else None
