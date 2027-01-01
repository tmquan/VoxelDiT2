"""Compare reconstructions on fully measured native cells."""

import torch

from ..inference import four_origins, reconstruct
from ..losses import rotated_prediction
from ..transforms import (
    FINE,
    fill_sections,
    grid_validity,
    match_measurements,
    measured,
    observed_samples,
    resample,
    smooth_residuals,
    ssim_windows,
    target_validity,
    valid_mean,
)
from ..transforms.shifts import random_shift, shifted_crop

VALIDATION_KEYS = tuple(
    f"{method}/{metric}"
    for method in ("trilinear", "backprojection", "model", "corrected")
    for metric in ("mae", "psnr", "ssim")
) + (
    "native_input/mae",
    "native_input/corrected_mae",
    "native_input/rotation_mae",
    "invalid_fraction",
)


def backprojection(x1, samples, spacing, valid=None):
    """Model-free control: three smooth residual updates, then the same final correction."""
    estimate = smooth_residuals(x1, samples, spacing, valid=valid)
    return match_measurements(estimate, samples, spacing, valid=valid)


def reconstruction_metrics(candidates, raw, spacing, valid=None):
    from torchmetrics.functional.image import structural_similarity_index_measure

    supervised = target_validity(raw, valid)
    metrics = {}
    windows = None
    for tag, volume in candidates.items():
        y, target = measured(volume, raw, spacing)
        if windows is None:
            d, h, w = target.shape[-3:]
            supervised = supervised[..., :d, :h, :w]
            windows = ssim_windows(supervised)
            if not windows.flatten(1).any(1).all():
                raise ValueError("Validation needs fully covered targets with a valid SSIM window")
        err = y - target
        metrics[f"{tag}/mae"] = valid_mean(err.abs(), supervised)
        metrics[f"{tag}/psnr"] = -10 * valid_mean(err.square(), supervised).clamp_min(1e-12).log10()
        # SSIM uses differences of local moments, which lose precision in BF16.
        with torch.autocast(y.device.type, enabled=False):
            _, scores = structural_similarity_index_measure(
                y.float(),
                target.float(),
                data_range=1.0,
                gaussian_kernel=False,
                kernel_size=3,
                return_full_image=True,
            )
        metrics[f"{tag}/ssim"] = valid_mean(scores, windows)
    return metrics


def evaluate_view(
    model,
    raw,
    spacing,
    observed,
    valid,
    *,
    side,
    steps,
    view,
    return_segmentation=False,
    origins=1,
    smooth_correction=False,
    artifacts=None,
    targets=None,
):
    """Evaluate both paths. Optional native fields are logits for 1 origin, scores for 4."""
    if origins not in (1, 4):
        raise ValueError("Expected 1 or 4 origins")
    if artifacts is not None and return_segmentation and targets is None:
        raise ValueError("Segmentation artifact metrics require native label support")
    predict = four_origins if origins == 4 else reconstruct

    def correct(estimate, samples, pitch, mask):
        if smooth_correction:
            estimate = smooth_residuals(estimate, samples, pitch, valid=mask)
        return match_measurements(estimate, samples, pitch, valid=mask)

    # Only the degraded measurements may constrain the synthetic reconstruction.
    samples, sample_mask = observed_samples(raw, spacing, observed, side, valid)
    x1 = resample(samples, observed, FINE, (side,) * 3)
    pred = predict(model, x1, observed, steps=steps)
    corrected = correct(pred, samples, observed, sample_mask)
    metrics = reconstruction_metrics(
        {
            "trilinear": x1,
            "backprojection": backprojection(x1, samples, observed, sample_mask),
            "model": pred,
            "corrected": corrected,
        },
        raw,
        spacing,
        valid,
    )

    native_input = resample(fill_sections(raw, valid), spacing, FINE, (side,) * 3)
    if return_segmentation:
        native, fields = predict(
            model, native_input, spacing, steps=steps, return_segmentation=True
        )
    else:
        native = predict(model, native_input, spacing, steps=steps)
    supervised = target_validity(raw, valid)
    y, target = measured(native, raw, spacing)
    metrics["native_input/mae"] = valid_mean((y - target).abs(), supervised)
    y, target = measured(correct(native, raw, spacing, valid), raw, spacing)
    metrics["native_input/corrected_mae"] = valid_mean((y - target).abs(), supervised)
    rotated = rotated_prediction(
        lambda x, pitch: predict(model, x, pitch, steps=steps), native_input, spacing, view
    )
    fine_mask = grid_validity(supervised, spacing, FINE, native.shape[-3:])
    metrics["native_input/rotation_mae"] = valid_mean((native - rotated).abs(), fine_mask)
    metrics["invalid_fraction"] = (~supervised).float().mean()
    if artifacts is not None:
        artifacts.gradients("model", pred, fine_mask, observed)
        artifacts.gradients("corrected", corrected, fine_mask, observed)
        # Fixed per view, independent of checkpoint, ensemble setting and rank sharding.
        origin = random_shift(artifacts.patch, view)
        moved = predict(
            model,
            shifted_crop(native_input, origin),
            spacing,
            steps=steps,
            return_segmentation=return_segmentation,
        )
        if return_segmentation:
            moved, other = moved
            keep = grid_validity((targets >= 0) & supervised, spacing, FINE, native.shape[-3:])
            for i, name in enumerate(("foreground", "medial")):
                first, second = fields[:, i : i + 1], other[:, i : i + 1]
                if origins == 1:
                    first = first.float().sigmoid()
                    second = (
                        second.float().sigmoid().masked_fill(~torch.isfinite(second), torch.nan)
                    )
                mask = keep[:, i : i + 1]
                artifacts.gradients(name, first, mask)
                artifacts.shift(name, first, second, origin, mask)
        artifacts.shift("native_input", native, moved, origin, fine_mask)
    result = metrics, x1, corrected
    return (result, fields) if return_segmentation else result
