"""Rank-zero TensorBoard summaries for continued pretraining."""

import torch


def log_training(writer, step, values, lr):
    for tag, value in zip(("loss", "native_mae", "seam"), values, strict=True):
        writer.add_scalar(f"train/{tag}", value, step)
    writer.add_scalar("train/lr", lr, step)


def log_validation(writer, step, name, row, x1, pred):
    for tag, value in row.items():
        writer.add_scalar(f"val/{name}/{tag}", value, step)
    # Columns: XY, XZ, YZ. Rows: degraded input, final reconstruction.
    centre = x1.size(-1) // 2
    views = [torch.cat([v[0, 0].select(axis, centre) for axis in range(3)], 1) for v in (x1, pred)]
    writer.add_image(f"val/{name}/input_above_prediction", torch.cat(views), step, dataformats="HW")
