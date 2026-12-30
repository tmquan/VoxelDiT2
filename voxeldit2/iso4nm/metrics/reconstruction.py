"""Compare reconstructions on fully measured native cells."""

import torch

from ..inference import reconstruct
from ..losses import rotated_prediction
from ..transforms import (
    FINE,
    fill_sections,
    grid_validity,
    match_measurements,
    measured,
    measurement_error,
    observed_samples,
    resample,
    ssim_windows,
    target_validity,
    valid_mean,
)

MONITOR = "val/mean_corrected_mae"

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
    estimate = x1
    for _ in range(3):
        error = measurement_error(estimate, samples, spacing, valid)
        estimate = (estimate + resample(error, spacing, FINE, x1.shape[-3:])).clamp_(0, 1)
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
    model, raw, spacing, observed, valid, *, side, steps, view, return_segmentation=False
):
    """Evaluate a fixed crop on both the synthetic and native observation paths."""
    # Only the degraded measurements may constrain the synthetic reconstruction.
    samples, sample_mask = observed_samples(raw, spacing, observed, side, valid)
    x1 = resample(samples, observed, FINE, (side,) * 3)
    pred = reconstruct(model, x1, observed, steps=steps)
    corrected = match_measurements(pred, samples, observed, valid=sample_mask)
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
        native, logits = reconstruct(
            model, native_input, spacing, steps=steps, return_segmentation=True
        )
    else:
        native = reconstruct(model, native_input, spacing, steps=steps)
    supervised = target_validity(raw, valid)
    y, target = measured(native, raw, spacing)
    metrics["native_input/mae"] = valid_mean((y - target).abs(), supervised)
    y, target = measured(match_measurements(native, raw, spacing, valid=valid), raw, spacing)
    metrics["native_input/corrected_mae"] = valid_mean((y - target).abs(), supervised)
    rotated = rotated_prediction(
        lambda x, pitch: reconstruct(model, x, pitch, steps=steps), native_input, spacing, view
    )
    fine_mask = grid_validity(supervised, spacing, FINE, native.shape[-3:])
    metrics["native_input/rotation_mae"] = valid_mean((native - rotated).abs(), fine_mask)
    metrics["invalid_fraction"] = (~supervised).float().mean()
    result = metrics, x1, corrected
    return (result, logits) if return_segmentation else result
