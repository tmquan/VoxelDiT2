"""Compare reconstructions on fully measured native cells."""

from ..transforms import FINE, match_measurements, measured, resample

VALIDATION_KEYS = tuple(
    f"{method}/{metric}"
    for method in ("trilinear", "backprojection", "model", "corrected")
    for metric in ("mae", "psnr", "ssim")
) + ("native_input/mae", "native_input/corrected_mae")


def backprojection(x1, samples, spacing):
    """Model-free control: three smooth residual updates, then the same final correction."""
    estimate = x1
    for _ in range(3):
        error = samples - resample(estimate, FINE, spacing, samples.shape[-3:])
        estimate = (estimate + resample(error, spacing, FINE, x1.shape[-3:])).clamp_(0, 1)
    return match_measurements(estimate, samples, spacing)


def reconstruction_metrics(candidates, raw, spacing):
    from torchmetrics.functional.image import structural_similarity_index_measure

    metrics = {}
    for tag, volume in candidates.items():
        y, target = measured(volume, raw, spacing)
        err = y - target
        metrics[f"{tag}/mae"] = err.abs().mean()
        metrics[f"{tag}/psnr"] = -10 * err.square().mean().clamp_min(1e-12).log10()
        metrics[f"{tag}/ssim"] = structural_similarity_index_measure(
            y,
            target,
            data_range=1.0,
            gaussian_kernel=False,
            kernel_size=3,
        )
    return metrics
