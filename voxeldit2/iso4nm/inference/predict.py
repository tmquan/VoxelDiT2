"""Reverse flow and tiled HDF5 reconstruction on the 4 nm grid."""

import math
import os
import re
import shutil
from contextlib import contextmanager
from itertools import pairwise, product
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import torch
from einops import rearrange
from tqdm import tqdm

from ..datasets import intensity_range, normalize, raw_spacing, section_validity
from ..models import predict_clean, validate_crop
from ..transforms import (
    FINE,
    fill_sections,
    grid_position,
    grid_shape,
    match_measurements,
    resample,
)


@torch.no_grad()
def reconstruct(model, x1, spacing, steps=1, *, return_segmentation=False):
    """Return the unprojected estimate and, on request, logits from the t=1 pass."""
    if steps < 1:
        raise ValueError("At least one reconstruction step required")
    state = x1
    for i in range(steps, 0, -1):
        if return_segmentation and i == steps:
            clean, logits = predict_clean(model, state, 1.0, spacing, return_segmentation=True)
        else:
            clean = predict_clean(model, state, i / steps, spacing)
        if i == 1:
            return (clean, logits) if return_segmentation else clean
        # Reverse Euler with v=(state-clean)/t and dt=-1/steps; never divide at t=0.
        state = torch.lerp(state, clean, 1 / i)


def tile_layout(side, patch, ar):
    validate_crop(side, patch, ar)
    # Advance by whole patches on every scale, keeping about 25% overlap.
    period = patch * (4 if ar else 1)
    if side <= period:
        raise ValueError(
            f"Overlapping tiles need a side larger than the {period}-voxel patch period"
        )
    stride = period * max(1, min((side - 1) // period, round(0.75 * side / period)))
    return stride, (side - stride) // 2


def _tile_axis(size, cells, pitch, fine, side, stride, halo):
    def native(i):
        return grid_position(i * fine, pitch)

    # Keep model origins patch-aligned. Move only the write cuts inside the overlap
    # so a measured cell is not corrected independently by two different tiles.
    cuts = [0]
    slack = min(halo, (stride - 1) // 2)
    for boundary in range(stride, size, stride):
        overlap = range(boundary - slack, min(boundary + slack + 1, size))
        shared = (i for i in overlap if native(i).is_integer())
        cuts.append(min(shared, key=lambda i: abs(i - boundary), default=boundary))
    cuts.append(size)

    for i, (lo, hi) in enumerate(pairwise(cuts)):
        start = i * stride - halo
        # Read neighbours for interpolation, but project only onto cells in this core.
        first = max(0, math.floor(native(start)) - 1)
        stop = min(cells, math.ceil(native(start + side)) + 1)
        position = native(lo)
        left = math.floor(position)
        right = min(cells, math.ceil(native(hi)))
        yield (
            slice(first, stop),
            start * fine - first * pitch,
            slice(lo - start, hi - start),
            slice(left - first, right - first),
            0 if left == position else left * pitch - lo * fine,
            slice(lo, hi),
        )


def _registration(raw, result, spacing):
    """Keep the source frame distinct from indices on the new 4 nm grid."""
    src, dst = raw.attrs, result.attrs

    def attribute(key):
        # h5py returns fixed-length strings as bytes and variable-length strings as str.
        value = src.get(key, "")
        return value.decode("utf-8") if isinstance(value, bytes) else value

    dst["resolution_zyx_nm"] = FINE
    dst["source_shape_zyx"] = raw.shape
    dst["source_spacing_zyx_nm"] = spacing
    for key in ("source", "orientation", "origin_zyx_nm"):
        if key in src:
            dst[key] = attribute(key)
    for key in (
        "cc_box_xyz",
        "offset_xyz",
        "mip",
        "cropped_region_offset_zyx",
        "cropped_region_shape_zyx",
    ):
        if key in src:
            dst[f"source_{key}"] = attribute(key)

    # Kasthuri boxes use exclusive X/Y ends and an inclusive Z end. Use
    # the actual shape to locate the first outer cell edge on reversed axes.
    offset = src.get("offset_xyz")
    box = re.fullmatch(r"x (\d+)-\d+, y (\d+)-\d+, z (\d+)-\d+", str(attribute("cc_box_xyz")))
    if box and offset is None:
        offset = tuple(map(int, box.groups()))
    orientation = str(attribute("orientation"))
    reverse = re.match(r"^([xyz](?:,\s*[xyz])*) reversed\b", orientation)
    if not orientation or reverse:
        flipped = np.array([axis in reverse[1] if reverse else False for axis in "zyx"])
        dst["voxel_step_zyx_nm"] = np.where(flipped, -1, 1) * FINE
        if offset is not None and "origin_zyx_nm" not in src:
            dst["origin_zyx_nm"] = (np.asarray(offset)[::-1] + flipped * raw.shape) * spacing

    if "cropped_region_offset_zyx" in src and "cropped_region_shape_zyx" in src:
        start = np.asarray(src["cropped_region_offset_zyx"])
        stop = start + src["cropped_region_shape_zyx"]
        # Include every fine cell intersecting the source region.
        first = np.asarray(grid_shape(start, spacing, FINE, cover=False))
        dst["cropped_region_offset_zyx"] = first
        dst["cropped_region_shape_zyx"] = grid_shape(stop, spacing, FINE) - first


@contextmanager
def _output(destination, shape, segmentation):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".partial") as tmp:
        with h5py.File(tmp.name, "w") as out:
            names = ("main", "foreground", "medial") if segmentation else ("main",)
            datasets = [out.create_dataset(name, shape, dtype="u1", chunks=True) for name in names]
            size = sum(
                math.prod(math.ceil(n / k) * k for n, k in zip(shape, ds.chunks, strict=True))
                for ds in datasets
            )
            required = size + max(2**20, size // 100)
            free = shutil.disk_usage(destination.parent).free
            if required > free:
                raise OSError(
                    f"Output requires {required:,} bytes including margin; {free:,} available"
                )
            for ds in datasets:
                ds.attrs["complete"] = False
            yield datasets
            for ds in datasets:
                ds.attrs["complete"] = True
        # Publish the closed HDF5 file atomically, without replacing a concurrent export.
        os.link(tmp.name, destination)


@torch.inference_mode()
def predict_volume(model, source, destination, side, spacing=None, steps=1, *, segmentation=False):
    if side < 1 or steps < 1:
        raise ValueError("Tile size and reconstruction steps must be positive")
    if segmentation and not model.segmentation_heads:
        raise ValueError("--segmentation requires an SFT checkpoint with both segmentation heads")
    device = next(model.parameters()).device
    model.eval()
    validate_crop(side, model.patch, model.ar)
    lo, hi = intensity_range(source)
    with h5py.File(source, "r") as f:
        raw = f["main"]
        spacing = raw_spacing(raw, spacing)
        shape = grid_shape(raw.shape, spacing, FINE)
        stride, halo = (side, 0) if max(shape) <= side else tile_layout(side, model.patch, model.ar)
        with _output(destination, shape, segmentation) as datasets:
            result, *maps = datasets
            for ds in datasets:
                _registration(raw, ds, spacing)
            for ds in maps:
                ds.attrs["score_scale"] = 1 / 255
                ds.attrs["flow_time"] = 1.0
                ds.attrs["measurement_consistency"] = False
            result.attrs["normalization_bounds"] = (lo, hi)
            result.attrs["diffusion_steps"] = steps
            result.attrs["measurement_consistency"] = True
            result.attrs["section_masking"] = True
            axes = [
                list(_tile_axis(n, m, s, h, side, stride, halo))
                for n, m, s, h in zip(shape, raw.shape, spacing, FINE, strict=True)
            ]
            for region in tqdm(product(*axes), total=math.prod(map(len, axes)), unit="tile"):
                src, offset, keep, samples, origin, dst = zip(*region, strict=True)
                pixels = torch.as_tensor(raw[src], device=device)
                valid = section_validity(pixels, lo)
                data = normalize(pixels, (lo, hi))
                x1 = resample(fill_sections(data, valid), spacing, FINE, (side,) * 3, offset)
                tile = rearrange(x1, "z y x -> 1 1 z y x")
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    prediction = reconstruct(
                        model, tile, spacing, steps, return_segmentation=segmentation
                    )
                if segmentation:
                    prediction, logits = prediction
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError(f"Non-finite segmentation at {dst}")
                    for i, ds in enumerate(maps):
                        score = logits[0, i][keep].float().sigmoid()
                        ds[dst] = score.mul_(255).round_().byte().cpu().numpy()
                    del logits
                core = rearrange(prediction, "1 1 z y x -> z y x")[keep]
                core_mask = valid[samples] if valid is not None else None
                core = match_measurements(core, data[samples], spacing, origin, valid=core_mask)
                if not torch.isfinite(core).all():
                    raise FloatingPointError(f"Non-finite prediction at {dst}")
                result[dst] = (core * (hi - lo) + lo).round().byte().cpu().numpy()
