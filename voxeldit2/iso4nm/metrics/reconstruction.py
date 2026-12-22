"""Compare the trilinear baseline and prediction on fully measured native cells."""

from ..transforms import measured


def reconstruction_metrics(x1, pred, raw, spacing):
    from torchmetrics.functional.image import structural_similarity_index_measure

    metrics = {}
    for tag, volume in (("trilinear", x1), ("model", pred)):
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
