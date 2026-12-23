"""Compare reconstructions on fully measured native cells."""

import torch.nn.functional as F

from ..transforms import (
    FINE,
    match_measurements,
    measured,
    measurement_error,
    resample,
    target_validity,
    valid_mean,
)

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
        err = y - target
        metrics[f"{tag}/mae"] = valid_mean(err.abs(), supervised)
        metrics[f"{tag}/psnr"] = -10 * valid_mean(err.square(), supervised).clamp_min(1e-12).log10()
        if windows is None:
            # Exclude every 3³ SSIM window touching a hole, not just its centre.
            d, h, w = target.shape[-3:]
            invalid = ~supervised[..., :d, :h, :w]
            windows = F.max_pool3d(invalid.float(), 3, stride=1, padding=1) == 0
        _, scores = structural_similarity_index_measure(
            y,
            target,
            data_range=1.0,
            gaussian_kernel=False,
            kernel_size=3,
            return_full_image=True,
        )
        metrics[f"{tag}/ssim"] = valid_mean(scores, windows)
    return metrics
