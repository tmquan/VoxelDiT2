"""Supervise fine predictions only at the resolution of the original annotations."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from ..transforms import FINE, grid_validity, measured
from ..transforms.shifts import shift_errors


class SegmentationStats(NamedTuple):
    """Per-head sums over supported crops, in foreground, medial order."""

    losses: torch.Tensor
    scores: torch.Tensor  # hard foreground Dice, medial MAE
    counts: torch.Tensor
    seams: torch.Tensor  # steps at patch faces beyond the slope beside them

    def detached(self):
        return torch.stack(self).detach()

    @classmethod
    def unpaired(cls, heads):
        # Give every parameter a zero gradient on unlabeled DDP ranks, without
        # allocating two full 480³ outputs or fabricating negative targets.
        zeros = torch.stack(
            [sum(p.flatten()[0] for p in head.parameters()) * 0 for head in heads.values()]
        )
        return cls(zeros, torch.zeros_like(zeros), torch.zeros_like(zeros), zeros)

    def metrics(self, prefix):
        metrics = {}
        for i, count in enumerate(self.counts.tolist()):
            if count:
                head, metric = (("foreground", "dice"), ("medial", "mae"))[i]
                metrics[f"{prefix}/{head}_loss"] = self.losses[i] / count
                metrics[f"{prefix}/{head}_{metric}"] = self.scores[i] / count
                metrics[f"{prefix}/{head}_seam"] = self.seams[i] / count
        return metrics


def _dice(pred, truth, valid):
    dims = (-3, -2, -1)
    overlap = (pred * truth * valid).sum(dims)
    mass = ((pred + truth) * valid).sum(dims)
    return (2 * overlap + 1e-6) / (mass + 1e-6)


def segmentation_shift(logits, reference, origin, support, spacing):
    """Use the original native label support; only probabilities move between views."""
    keep = grid_validity(support, spacing, FINE, logits.shape[-3:])
    errors, counts = shift_errors(
        logits.float().sigmoid(), reference.float().sigmoid(), origin, keep
    )
    # A sigmoid would otherwise turn infinite reference logits into finite targets.
    return torch.stack((errors.masked_fill(~torch.isfinite(reference).all(), torch.nan), counts))


def face_seams(fine, patch, valid=None):
    """Mean squared step at patch faces, per sample and channel, beyond the slope beside it.

    The labels cannot say where a patch ends. A ramp that crosses a face costs nothing;
    a step that only the face explains does.
    """
    if patch < 2 or fine.size(-1) < 2 * patch:
        return fine.new_zeros(fine.shape[:2])

    def stencil(volume, axis):
        return volume.movedim(axis, -1)[..., patch - 2 :].unfold(-1, 4, patch)

    total = count = 0
    for axis in (-3, -2, -1):
        before, last, first, after = stencil(fine, axis).unbind(-1)
        excess = (first - last) - 0.5 * ((last - before) + (after - first))
        error = excess.square()
        if valid is None:
            count += error[0, 0].numel()
        else:
            support = stencil(valid, axis).all(-1)
            error = error * support
            count = count + support.sum((-3, -2, -1))
        total = total + error.sum((-3, -2, -1))
    return total / (count if valid is None else count.clamp_min(1))


def segmentation_loss(
    logits, targets, spacing, valid, *, patch=0, on_prediction=None, probabilities=False
):
    """Compute masked losses per native crop, leaving cross-rank normalization to Lightning."""
    with torch.autocast(logits.device.type, enabled=False):
        fine = logits.float() if probabilities else logits.float().sigmoid()
        native, target = measured(fine, targets, spacing)
        if native.shape != target.shape:
            raise ValueError("Expected two native target channels aligned with the image")
        d, h, w = native.shape[-3:]
        keep = (target >= 0) & valid[..., :d, :h, :w]
        if on_prediction is not None:
            on_prediction(fine.detach(), native.detach(), target, keep)

        mask, medial = native.unbind(1)
        foreground, distance = target.float().clamp_min(0).unbind(1)
        mask_valid, medial_valid = keep.unbind(1)
        sizes = keep.sum((-3, -2, -1))
        mask_n, medial_n = sizes.clamp_min(1).unbind(1)
        # The projected probabilities (not the logits) are the native observations.
        # Avoid a device-side BCE assertion on a failed rank; report NaNs collectively.
        bce = F.binary_cross_entropy(mask.nan_to_num().clamp(0, 1), foreground, reduction="none")
        bce = (bce * mask_valid).sum((-3, -2, -1)) / mask_n
        mask_loss = 0.5 * (bce + 1 - _dice(mask, foreground, mask_valid))
        regression = F.smooth_l1_loss(medial, distance, beta=0.1, reduction="none")
        medial_loss = (regression * medial_valid).sum((-3, -2, -1)) / medial_n
        present = sizes > 0
        losses = torch.stack((mask_loss, medial_loss), dim=1)
        losses = (losses * present).sum(0).masked_fill(~torch.isfinite(logits).all(), torch.nan)
        fine_keep = grid_validity(keep, spacing, FINE, fine.shape[-3:]) if patch else None
        seams = face_seams(fine, patch, fine_keep).sum(0)

        with torch.no_grad():
            dice = _dice((mask >= 0.5).float(), foreground, mask_valid)
            mae = ((medial - distance).abs() * medial_valid).sum((-3, -2, -1)) / medial_n
            scores = (torch.stack((dice, mae), dim=1) * present).sum(0)
        return SegmentationStats(losses, scores, present.sum(0).float(), seams)
