"""Rank-zero TensorBoard summaries for continued pretraining."""

from einops import rearrange


def log_training(writer, step, values, lr):
    for tag, value in zip(("loss", "native_mae", "seam"), values, strict=True):
        writer.add_scalar(f"train/{tag}", value, step)
    writer.add_scalar("train/lr", lr, step)


def log_validation(writer, step, name, row, x1, pred):
    for tag, value in row.items():
        writer.add_scalar(f"val/{name}/{tag}", value, step)
    # Columns: XY, XZ, YZ. Rows: degraded input, final reconstruction.
    centre = x1.size(-1) // 2
    planes = []
    for sample in (x1, pred):
        volume = rearrange(sample, "1 1 z y x -> z y x")
        planes.extend((volume[centre, :, :], volume[:, centre, :], volume[:, :, centre]))
    panel = rearrange(planes, "(row view) h w -> (row h) (view w)", row=2, view=3)
    writer.add_image(f"val/{name}/input_above_prediction", panel, step, dataformats="HW")
