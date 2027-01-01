"""Degraded at t=1, clean at t=0. Only measured voxels supply intensity targets."""

import torch
from einops import rearrange

from ..models import predict_clean
from ..transforms import (
    FINE,
    clean_lift,
    drop_sections,
    fill_sections,
    grid_validity,
    measured,
    observed_samples,
    resample,
    target_validity,
    valid_mean,
)
from ..transforms.shifts import shift_errors, shifted_crop
from .segmentation import segmentation_shift


def seam_loss(correction, patch, valid=None):
    """Penalize jumps introduced at patch faces, not edges already in the input."""
    if correction.size(-1) <= patch:
        return correction.new_zeros(())
    jumps = []
    for axis in (-3, -2, -1):
        lines = correction.movedim(axis, -1)
        left, right = slice(patch - 1, -1, patch), slice(patch, None, patch)
        jump = (lines[..., right] - lines[..., left]).square()
        if valid is None:
            jumps.append(jump.mean())
        else:
            mask = valid.movedim(axis, -1)
            both = mask[..., right] & mask[..., left]
            jumps.append((jump * both).sum() / both.sum().clamp_min(1))
    return torch.stack(jumps).mean()


@torch.no_grad()
def rotated_prediction(predict, state, spacing, plane):
    """Quarter-turn the exact same state and pitches, then undo the output rotation."""
    i, j = ((0, 2), (0, 1), (1, 2))[plane % 3]
    axes = (i - 3, j - 3)
    pitch = list(spacing)
    pitch[i], pitch[j] = pitch[j], pitch[i]
    rotated = predict(torch.rot90(state, 1, axes), tuple(pitch))
    return torch.rot90(rotated, -1, axes)


def flow_loss(
    model,
    raw,
    spacing,
    observed,
    side,
    patch,
    seed,
    *,
    valid=None,
    section_axes=0,
    section_dropout=0.0,
    mse_weight=1.0,
    mae_weight=1.0,
    seam_weight=0.2,
    rotation_weight=0.0,
    rotation_plane=0,
    shift=None,
    shift_support=None,
    on_prediction=None,
    return_segmentation=False,
):
    if shift_support is not None and (not return_segmentation or shift is None):
        raise ValueError("Label support requires a paired shift probe")
    rng = torch.Generator(device=raw.device).manual_seed(seed)
    samples, sample_mask = observed_samples(
        raw, spacing, observed, side, valid, rng, section_axes=section_axes
    )
    t = torch.rand(len(raw), device=raw.device, generator=rng).mul_(1.25).clamp_max_(1)
    samples, dropped = drop_sections(samples, sample_mask, section_axes, section_dropout, rng)
    x1 = resample(samples, observed, FINE, (side,) * 3)
    if return_segmentation:
        # The heads see the same endpoint as inference, never the clean part of a flow blend.
        t.fill_(1)
        state = x1
    else:
        x0 = clean_lift(fill_sections(raw, valid, section_axes), spacing, side)
        # A synthetic gap must not see its clean section through the straight-line path.
        t.masked_fill_(dropped >= 0, 1)
        state = torch.lerp(x0, x1, rearrange(t, "batch -> batch 1 1 1 1"))
    if rotation_weight:
        # One stop-gradient reference before the main pass avoids a second 480³ graph.
        reference = rotated_prediction(
            lambda x, pitch: predict_clean(model, x, t[:1], pitch),
            state[:1],
            observed,
            rotation_plane,
        )
    if shift is not None:
        # Probe the exact flow state, including its noise, time and any synthetic gap.
        with torch.no_grad():
            moved = predict_clean(
                model,
                shifted_crop(state[:1], shift),
                t[:1],
                observed,
                return_segmentation=shift_support is not None,
            )
            if shift_support is not None:
                moved, moved_logits = moved
    if return_segmentation:
        pred, logits = predict_clean(model, state, t, observed, return_segmentation=True)
    else:
        pred = predict_clean(model, state, t, observed)
    if on_prediction is not None:
        on_prediction(x1, state, pred.detach(), t, dropped)
    # Only the original EM decides supervision. Never mask a synthetic gap in x1.
    supervised = target_validity(raw, valid)
    projected, target = measured(pred, raw, spacing)
    error = projected - target
    mse = valid_mean(error.square(), supervised)
    mae = valid_mean(error.abs(), supervised)
    fine_mask = grid_validity(supervised, spacing, FINE, pred.shape[-3:])
    seam = seam_loss(pred - state, patch, fine_mask)
    rotation = pred.new_zeros(())
    if rotation_weight:
        rotation = valid_mean((pred[:1] - reference).abs(), fine_mask[:1])
    loss = mse_weight * mse + mae_weight * mae + seam_weight * seam + rotation_weight * rotation
    result = loss, mae.detach(), seam.detach(), rotation.detach(), (dropped >= 0).float().mean()
    if shift is not None:
        image = shift_errors(pred[:1], moved, shift, fine_mask[:1])
        heads = image.new_zeros(2, 2)
        if shift_support is not None:
            support = supervised[:1] & shift_support[:1]
            heads = segmentation_shift(logits[:1], moved_logits, shift, support, spacing)
        result += (torch.cat((image, heads), dim=1),)
    return (result, logits) if return_segmentation else result
