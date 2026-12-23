"""Rank-zero TensorBoard summaries for continued pretraining."""

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont

from ..transforms import FINE


def log_training(writer, step, values, lr, rotation_mae):
    tags = ("loss", "native_mae", "seam", "section_dropout_fraction", "invalid_fraction")
    for tag, value in zip(tags, values, strict=True):
        writer.add_scalar(f"train/{tag}", value, step)
    if rotation_mae is not None:
        writer.add_scalar("train/rotation_mae", rotation_mae, step)
    writer.add_scalar("train/lr", lr, step)


def _midplanes(batch, side, spacing=FINE):
    """Copy only the first crop's XY, XZ and YZ planes, never the full volume."""
    volume = rearrange(batch[:1], "1 1 z y x -> z y x")
    mid = side // 2
    if tuple(spacing) == FINE:
        planes = [volume[mid], volume[:, mid], volume[:, :, mid]]
    else:
        # Select the measured cell containing each 4 nm centre, including fractional pitches.
        centres = torch.arange(side, device=volume.device, dtype=torch.float64) + 0.5
        z, y, x = ((centres * h / pitch).long() for h, pitch in zip(FINE, spacing, strict=True))
        planes = [
            volume[z[mid], y[:, None], x],
            volume[z[:, None], y[mid], x],
            volume[z[:, None], y, x[mid]],
        ]
    strip = rearrange(planes, "view h w -> h (view w)")
    return strip.clamp(0, 1).mul_(255).round_().byte().cpu()


@torch.no_grad()
def capture_panel(
    raw, spacing, observed, x1, pred, *, state=None, t=None, steps=None, valid=None, dropped=-1
):
    """Snapshot the tensors used for this forward pass as compact CPU image rows."""
    side = x1.size(-1)

    def pitch(values):
        return " x ".join(f"{s:g}" for s in values) + " nm"

    source = "Noisy observation" if state is not None else "Degraded input"
    if dropped >= 0:
        axis = "ZYX"[spacing.index(max(spacing))]
        source = f"Synthetic gap {axis}={dropped}"
    rows = [(source, f"x1  /  {pitch(observed)}", _midplanes(x1, side))]
    if state is not None:
        rows.append(("Model input", f"x(t)  /  t = {t[0].item():.3f}", _midplanes(state, side)))
        method = "x0 estimate  /  one pass"
    else:
        method = f"Corrected  /  {steps} Euler step{'s' if steps != 1 else ''}"
    rows.append(("Denoised output", method, _midplanes(pred, side)))
    rows.append(("Measured EM", f"Native  /  {pitch(spacing)}", _midplanes(raw, side, spacing)))
    if valid is not None and not valid[0].all():
        rows.append(
            ("Valid targets", "Black = excluded", _midplanes(valid[:1].float(), side, spacing))
        )
    return rows


def log_panel(writer, step, stage, name, rows, *, sample_step):
    """Keep the labels outside the data so no EM pixels are hidden."""
    side = max(180, rows[0][2].size(0))
    pad, gap, header = side // 18, side // 90, side // 4
    font = ImageFont.load_default(size=side // 14)
    small = ImageFont.load_default(size=side // 19)
    image = Image.new("RGB", (4 * side, header + len(rows) * (side + gap)), "#101721")
    draw = ImageDraw.Draw(image)
    title = f"{stage.upper()} / {name}"
    timing = f"Sample {sample_step:,}  /  End {step:,}" if stage == "train" else f"Step {step:,}"
    draw.text((pad, header // 3), title, "#f2f6fc", font, anchor="lm")
    draw.text((pad, 2 * header // 3), timing, "#b4c4d8", small, anchor="lm")
    for col, axis in enumerate(("XY", "XZ", "YZ")):
        draw.text(((col + 1.5) * side, header // 2), axis, "#f2f6fc", font, anchor="mm")
    for index, (label, detail, strip) in enumerate(rows):
        top = header + index * (side + gap)
        color = "#62e2c3" if label == "Denoised output" else "#b7d8ff"
        draw.text((pad, top + side * 0.45), label, color, font, anchor="lm")
        draw.text((pad, top + side * 0.55), detail, "#b4c4d8", small, anchor="lm")
        pixels = Image.fromarray(strip.numpy())
        if pixels.height != side:
            pixels = pixels.resize((3 * side, side), Image.Resampling.NEAREST)
        image.paste(pixels, (side, top))

    prefix = f"{stage}/{name}"
    writer.add_image(f"{prefix}/input_above_prediction", np.asarray(image), step, dataformats="HWC")
    legend = "\n".join(
        f"{i}. **{label}**: {detail}" for i, (label, detail, _) in enumerate(rows, 1)
    )
    explanation = (
        "The model sees x(t), not x1 unless t = 1. The output is its single clean estimate "
        "before the optimizer update. Axes reflect training augmentation. A synthetic gap "
        "hides only the indicated input section (zero-based); its target is retained."
        if stage == "train"
        else "The model starts at x1. The denoised output is corrected once using only the "
        "degraded measurements. The measured EM is the scoring target, not a correction input."
    )
    writer.add_text(
        f"{prefix}/legend",
        f"**{title}** · sample step {sample_step:,} · epoch end {step:,}  \n"
        "Columns: XY (fixed Z), XZ (fixed Y), YZ (fixed X). Spacing is ZYX.\n\n"
        f"{legend}\n\n{explanation}\n\n"
        "Measured EM is shown on the 4 nm grid for comparison, not a 4 nm label. "
        "In Valid targets, black means a defect or a black measured voxel. Synthetic input gaps remain supervised.",
        step,
    )


def log_validation(writer, step, name, row, panel):
    for tag, value in row.items():
        writer.add_scalar(f"val/{name}/{tag}", value, step)
    log_panel(writer, step, "val", name, panel, sample_step=step)
