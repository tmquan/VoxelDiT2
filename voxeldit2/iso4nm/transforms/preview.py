"""Compact, detached views of one prediction and its measured reference."""

import torch
import torch.nn.functional as F
from einops import rearrange

from .fine_grid import FINE, native_shape


def _midplanes(batch, side, spacing=FINE):
    volume = rearrange(batch[:1], "1 1 z y x -> z y x")
    mid = side // 2
    if tuple(spacing) == FINE:
        planes = [volume[mid], volume[:, mid], volume[:, :, mid]]
    else:
        # Native loss maps omit partial cells. Pad their display and validity mask together.
        shape = native_shape(side, spacing)
        if volume.shape != shape:
            dz, dy, dx = (n - m for n, m in zip(shape, volume.shape, strict=True))
            volume = F.pad(volume, (0, dx, 0, dy, 0, dz))
        # Select the native cell containing each 4 nm centre, including fractional pitches.
        centres = torch.arange(side, device=volume.device, dtype=torch.float64) + 0.5
        z, y, x = ((centres * h / pitch).long() for h, pitch in zip(FINE, spacing, strict=True))
        planes = [
            volume[z[mid], y[:, None], x],
            volume[z[:, None], y[mid], x],
            volume[z[:, None], y, x[mid]],
        ]
    strip = rearrange(planes, "view h w -> h (view w)")
    return strip.float().clamp(0, 1).mul_(255).round_().byte().cpu()


@torch.no_grad()
def capture_segmentation(raw, spacing, fine, native, targets, keep):
    """Retain only co-registered XY/XZ/YZ strips from a supported paired crop."""
    supported = keep.flatten(2).any(2).sum(1)
    i = supported.argmax().item()
    if not supported[i]:
        return None
    side = fine.size(-1)
    image = _midplanes(raw[i : i + 1], side, spacing)
    strips = []
    for channel in range(2):
        crop = (slice(i, i + 1), slice(channel, channel + 1))
        strips.append(
            torch.stack(
                [
                    _midplanes(fine[crop], side),
                    _midplanes(native[crop], side, spacing),
                    _midplanes(targets[crop], side, spacing),
                    _midplanes(keep[crop], side, spacing),
                ]
            )
        )
    return tuple(spacing), image, torch.stack(strips)


@torch.no_grad()
def capture_panel(
    raw,
    spacing,
    observed,
    x1,
    pred,
    *,
    state=None,
    t=None,
    steps=None,
    valid=None,
    dropped=-1,
    section_axis=0,
):
    """Keep only the first crop's XY, XZ and YZ planes on CPU."""
    side = x1.size(-1)

    def pitch(values):
        return " x ".join(f"{s:g}" for s in values) + " nm"

    source = "Noisy observation" if state is not None else "Degraded input"
    if dropped >= 0:
        source = f"Synthetic gap {'ZYX'[section_axis]}={dropped}"
    rows = [(source, f"x1  /  {pitch(observed)}", _midplanes(x1, side))]
    if state is not None:
        rows.append(("Model input", f"x(t)  /  t = {t[0].item():.3f}", _midplanes(state, side)))
        method = "x0 estimate  /  one pass"
    else:
        method = f"Corrected  /  {steps} Euler step{'s' if steps != 1 else ''}"
    rows.append(("Denoised output", method, _midplanes(pred, side)))
    rows.append(("Measured EM", f"Native  /  {pitch(spacing)}", _midplanes(raw, side, spacing)))
    if valid is not None and not valid[0].all():
        rows.append(("Valid targets", "Black = excluded", _midplanes(valid, side, spacing)))
    return rows
