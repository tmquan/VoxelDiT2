"""Degraded at t=1, clean at t=0. Only measured voxels supply intensity targets."""

import torch
import torch.nn.functional as F
from einops import rearrange

from ..models import predict_clean
from ..transforms import clean_lift, measured, observation


def seam_loss(correction, patch):
    """Penalize jumps introduced at patch faces, not edges already in the input."""
    if correction.size(-1) <= patch:
        return correction.new_zeros(())
    jumps = []
    for axis in (-3, -2, -1):
        lines = correction.movedim(axis, -1)
        jumps.append(
            (lines[..., patch::patch] - lines[..., patch - 1 : -1 : patch]).square().mean()
        )
    return torch.stack(jumps).mean()


def flow_loss(model, raw, spacing, observed, side, patch, seed, *, on_prediction=None):
    rng = torch.Generator(device=raw.device).manual_seed(seed)
    x1 = observation(raw, spacing, observed, side, rng)
    # This lift defines the path, never a fabricated high-resolution label.
    x0 = clean_lift(raw, spacing, side)
    t = torch.rand(len(raw), device=raw.device, generator=rng).mul_(1.25).clamp_max_(1)
    state = torch.lerp(x0, x1, rearrange(t, "batch -> batch 1 1 1 1"))
    pred = predict_clean(model, state, t, observed)
    if on_prediction is not None:
        on_prediction(x1, state, pred.detach(), t)
    projected, target = measured(pred, raw, spacing)
    mse = F.mse_loss(projected, target)
    mae = F.l1_loss(projected, target)
    seam = seam_loss(pred - state, patch)
    return mse + 0.1 * mae + 0.05 * seam, mae.detach(), seam.detach()
