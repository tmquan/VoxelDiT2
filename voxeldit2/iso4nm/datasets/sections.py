"""Find spatially coherent dropouts in the original uint8 section images."""

import torch
import torch.nn.functional as F

from ..transforms import ssim_windows


def section_validity(raw, low):
    """Return a ZYX validity mask, or None for a clean crop. Never threshold normalized EM."""
    dark = raw <= low
    if low == 0 and len(raw) > 1:
        # Without a calibrated black level, also catch dim, nonzero section dropouts.
        dark[1:] |= raw[1:] < raw[:-1] // 3
        dark[:-1] |= raw[:-1] < raw[1:] // 3

    # A clipped pixel alone is not a defect. Require a dense dark XY neighbourhood.
    suspect = dark.any(axis=(1, 2))
    if not suspect.any():
        return None
    planes = torch.from_numpy(dark[suspect]).float()
    density = F.avg_pool2d(planes, 5, stride=1, padding=2, count_include_pad=False)
    dark[suspect] &= (F.max_pool2d(density, 5, stride=1, padding=2) >= 0.8).numpy()
    return ~dark if dark.any() else None


def severely_damaged(valid):
    """Reject a large hole in one section even if the rest of the cube is healthy."""
    if valid is None:
        return False
    coverage = valid.mean(axis=(1, 2))
    return coverage.min() < 0.75 or coverage.mean() < 0.95


def scorable(raw, low, valid, covered):
    """A valid SSIM window also guarantees nonempty MAE and PSNR support."""
    z, y, x = covered
    keep = raw[:z, :y, :x] > low
    if valid is not None:
        keep &= valid[:z, :y, :x]
    # Most crops already have a valid reflected window at the first corner.
    return keep[:2, :2, :2].all() or ssim_windows(torch.from_numpy(keep)[None, None]).any().item()
