"""Native instance supervision. A negative target means unknown, not a negative example."""

import math
import os
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
import torch

HALO_NM = 128
THICKNESS_LEVELS = 96  # radii tested per crop for the local thickness
TARGET_VERSION = "foreground-inner/local-thickness-96-interpolated/1"  # names stored targets


def label_paths(root, pairs):
    """Resolve explicit pairs, rejecting ambiguous aliases even across dataset groups."""
    paths, identities = {}, set()
    for pair in pairs or ():
        if set(pair) != {"raw", "label"}:
            raise ValueError("Each label pair requires raw and label paths")
        for name in pair.values():
            if not name or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Expected a relative path under data_root: {name!r}")
        raw, label = root / pair["raw"], root / pair["label"]
        stat = label.stat()
        key = (stat.st_dev, stat.st_ino)
        if raw in paths or key in identities:
            raise ValueError(f"Duplicate raw or shared label file: {raw}, {label}")
        paths[raw] = label
        identities.add(key)
    return paths, identities


def label_metadata(root, path, raw, spacing, zero_is_background):
    if type(zero_is_background) is not bool:
        raise ValueError("zero_is_background must be boolean")
    with h5py.File(path, "r") as f:
        ids = f.get("main")
        if (
            not isinstance(ids, h5py.Dataset)
            or ids.dtype.kind not in "iu"
            or ids.shape != raw.shape
        ):
            raise ValueError(f"{path}: expected integer main[Z,Y,X] matching {raw.shape}")
        if not f.attrs.get("complete", True) or not ids.attrs.get("complete", True):
            raise ValueError(f"{path}: incomplete labels")
        for volume in (raw, ids):
            axes = volume.attrs.get("axes", "ZYX")
            if isinstance(axes, bytes):
                axes = axes.decode()
            if str(axes).upper() != "ZYX":
                raise ValueError(f"{path}: paired EM and labels require ZYX axes")
        for key in ("resolution_zyx_nm", "voxel_size_nm_zyx"):
            if key in ids.attrs and not np.array_equal(ids.attrs[key], spacing):
                raise ValueError(f"{path}: label {key} conflicts with EM spacing")
        for key in (
            "origin_zyx_nm",
            "voxel_step_zyx_nm",
            "orientation",
            "offset_xyz",
            "cropped_region_offset_zyx",
            "cropped_region_shape_zyx",
            "cc_box_xyz",
            "mip",
            "source_z_range",
        ):
            if (
                key in ids.attrs
                and key in raw.attrs
                and not np.array_equal(ids.attrs[key], raw.attrs[key])
            ):
                raise ValueError(f"{path}: label {key} conflicts with EM registration")
        return {
            "path": str(path.relative_to(root)),
            "dtype": ids.dtype.str,
            "zero_is_background": zero_is_background,
            "halo_nm": HALO_NM,
        }


class Labels(NamedTuple):
    """Native IDs with their halo, kept until the batch reaches its device."""

    ids: torch.Tensor  # signed view of the same width: torch cannot hold every unsigned type
    dtype: str
    core: tuple  # (start, stop) of the crop inside the halo, per axis
    spacing: tuple
    zero_is_background: bool
    axes: tuple = (0, 1, 2)
    flips: tuple = ()


def _module(array):
    """NumPy for host arrays, CuPy for device arrays."""
    if isinstance(array, np.ndarray):
        return np
    import cupy

    return cupy


def _edt(mask, spacing, *, indices=False):
    """Distance in nm from each true voxel to the nearest false one, where the array lives."""
    if isinstance(mask, np.ndarray):
        from scipy.ndimage import distance_transform_edt

        return distance_transform_edt(mask, sampling=spacing, return_indices=indices)
    import cupy
    from cucim.core.operations.morphology import distance_transform_edt

    nearest = distance_transform_edt(
        mask, sampling=spacing, return_distances=False, return_indices=True
    )
    # cuCIM returns float32 distances. The nearest sites are exact, so measure them in float64.
    square = 0
    for axis, (size, pitch) in enumerate(zip(mask.shape, spacing, strict=True)):
        here = cupy.arange(size).reshape([-1 if a == axis else 1 for a in range(3)])
        square = square + cupy.square((nearest[axis] - here) * pitch)
    distance = cupy.sqrt(square)
    return (distance, nearest) if indices else distance


def _local_thickness(distance, spacing, levels=THICKNESS_LEVELS):
    """Radius of the largest inscribed ball that covers each voxel with a positive distance.

    A voxel at distance r from the boundary is the center of a ball of radius r inside its
    instance. Radii are tested on a geometric ladder. A voxel covered at one radius but not
    at the next has a thickness between the two. It is interpolated from how far the voxel
    lies inside the smaller balls and outside the larger ones, as far as the larger balls
    provably belong to its own instance. A center line with no deeper voxel in reach keeps
    its own distance, so its soft distance stays one.
    """
    xp = _module(distance)
    radius = distance.copy()
    inside = distance > 0
    if not inside.any():
        return radius
    low, high = float(distance[inside].min()), float(distance.max())
    if low == high:
        return radius
    # Every voxel is the center of its own ball, so the first radius covers them all.
    below, covered, reach, size = low, inside, xp.zeros_like(distance), None
    for level in np.geomspace(low, high, levels)[1:].clip(max=high):
        core = distance >= level
        if (count := int(core.sum())) != size:
            # The deep voxels only shrink: an equal count is the same set and the same map.
            size, ahead = count, _edt(~core, spacing)
        reached = inside & (ahead < level)
        lost = covered & ~reached
        slack, short, depth = below - reach[lost], ahead[lost] - level, distance[lost]
        # Balls of two instances never overlap, so a deeper voxel nearer than depth + level
        # is in this instance. Evidence from farther away fades out.
        trust = xp.clip(1 - short / depth, 0, 1)
        estimate = below + (level - below) * slack / (slack + short) * trust
        radius[lost] = xp.maximum(radius[lost], estimate)
        below, covered, reach = level, reached, ahead
    radius[covered] = high
    return radius


def native_targets(ids, spacing, *, zero_is_background=False):
    """Return foreground and normalized distance on the original, unrotated ZYX grid.

    Foreground is one inside an instance and zero on its boundary and on known
    background. The boundary is every instance voxel with a face neighbor of a
    different known ID. Over known IDs it equals ``skimage.segmentation.
    find_boundaries(ids, connectivity=1, mode="inner", background=0)``.

    The soft distance is the distance to that boundary divided by the local thickness.
    It is one along the center line of an instance and zero wherever foreground is zero.
    A CuPy array is processed on its GPU with cuCIM and returns CuPy targets.
    """
    xp = _module(ids)
    # Never cast large instance IDs through floating point. Unsigned all-ones is void.
    known = ids >= 0 if ids.dtype.kind == "i" else ids != ids.dtype.type(np.iinfo(ids.dtype).max)
    if not zero_is_background:
        known &= ids != 0
    support = known.copy()
    boundary = xp.zeros_like(known)
    for axis in range(3):
        label, valid, edge, keep = (a.swapaxes(0, axis) for a in (ids, known, boundary, support))
        change = (label[1:] != label[:-1]) & valid[1:] & valid[:-1]
        edge[1:] |= change
        edge[:-1] |= change
        # A missing neighbor is not evidence for a membrane or for its absence.
        keep[1:] &= valid[:-1]
        keep[:-1] &= valid[1:]

    foreground = ~boundary
    if zero_is_background:
        # Mode "inner" outlines instances from the inside. Background is not an
        # instance: it needs no outline of its own and is never foreground.
        boundary &= ids != 0
        foreground &= ids != 0
    # A known transition still proves a boundary even if another face touches void.
    support |= boundary
    targets = xp.full((2, *ids.shape), -1, dtype=np.float16)
    targets[0][support] = foreground[support]
    # The soft distance is masked by the foreground: zero on boundary and background.
    targets[1][support & ~foreground] = 0
    if not boundary.any():
        return targets

    # A path to another instance must cross our own marked face first. One EDT
    # therefore suffices; discard distances whose nearest seed is an unknown interface.
    distance, nearest = _edt(support & ~boundary, spacing, indices=True)
    interior = support & foreground & support[tuple(nearest)]
    distance[~interior] = 0
    # Dividing by the local thickness scores every center line one, thin branches included.
    radius = _local_thickness(distance, spacing)
    targets[1][interior] = distance[interior] / radius[interior]
    return targets


def _halo(shape, region, spacing, exclude_z):
    """Expand a crop by a physical halo, never crossing the held-out split."""
    bounds = [(0, n) for n in shape]
    if exclude_z:
        lo, hi = exclude_z
        bounds[0] = (0, lo) if region[0].stop <= lo else (hi, shape[0])
    expanded, core = [], []
    for part, pitch, (lo, hi) in zip(region, spacing, bounds, strict=True):
        margin = math.ceil(HALO_NM / pitch)
        start = max(lo, part.start - margin)
        expanded.append(slice(start, min(hi, part.stop + margin)))
        core.append(slice(part.start - start, part.stop - start))
    return tuple(expanded), tuple(core)


def read_targets(labels, region, spacing, exclude_z, zero_is_background):
    """Build both targets with a physical halo, never crossing the held-out split."""
    expanded, core = _halo(labels.shape, region, spacing, exclude_z)
    targets = native_targets(labels[expanded], spacing, zero_is_background=zero_is_background)
    return targets[(slice(None), *core)].copy()


def read_labels(labels, region, spacing, exclude_z, zero_is_background):
    """Read the IDs that ``resolve_targets`` turns into both targets on the batch's device."""
    expanded, core = _halo(labels.shape, region, spacing, exclude_z)
    ids = labels[expanded]
    bits = torch.from_numpy(ids.view(f"i{ids.dtype.itemsize}"))
    core = tuple((part.start, part.stop) for part in core)
    return Labels(bits, ids.dtype.str, core, tuple(spacing), zero_is_background)


def resolve_targets(labels):
    """Compute deferred targets where the IDs live: cuCIM on a GPU, SciPy on the host."""
    maps = []
    for item in labels:
        core = (slice(None), *(slice(*part) for part in item.core))
        if item.ids.is_cuda:
            import cupy

            # Share torch's stream so the IDs have arrived and the consumer can wait for us.
            stream = torch.cuda.current_stream(item.ids.device)
            with (
                cupy.cuda.Device(item.ids.device.index),
                cupy.cuda.ExternalStream(stream.cuda_stream),
            ):
                ids = cupy.asarray(item.ids).view(item.dtype)
                targets = native_targets(
                    ids, item.spacing, zero_is_background=item.zero_is_background
                )
                # Copy out of CuPy's pool, then let its buffers go only once they are idle.
                targets = torch.as_tensor(targets[core], device=item.ids.device).clone()
                stream.synchronize()
        else:
            ids = item.ids.numpy().view(item.dtype)
            targets = native_targets(ids, item.spacing, zero_is_background=item.zero_is_background)
            targets = torch.from_numpy(targets[core].copy())
        targets = targets.permute(0, *(axis + 1 for axis in item.axes))
        if item.flips:
            targets = targets.flip([axis + 1 for axis in item.flips])
        maps.append(targets)
    return torch.stack(maps)


def target_file(cache, label):
    """Where the targets of one label volume are stored, mirroring its path under data_root."""
    return Path(cache).expanduser() / Path(label).with_suffix(".targets.h5")


def _target_key(labels, spacing, zero_is_background):
    stat = Path(labels).stat()
    return {
        "definition": TARGET_VERSION,
        "label_bytes": stat.st_size,
        "label_mtime_ns": stat.st_mtime_ns,
        "spacing": [float(pitch) for pitch in spacing],
        "zero_is_background": bool(zero_is_background),
    }


def write_target_file(labels, destination, spacing, zero_is_background, *, device=None):
    """Compute both targets once for a whole label volume and store them for cropping.

    A volume sees all of itself, so no instance is cut by a crop or its halo.
    """
    labels, destination = Path(labels), Path(destination)
    key = _target_key(labels, spacing, zero_is_background)
    with h5py.File(labels, "r") as f:
        ids = f["main"][...]
    if device is not None and torch.device(device).type == "cuda":
        import cupy

        with cupy.cuda.Device(torch.device(device).index or 0):
            volume = cupy.asarray(ids)
            targets = cupy.asnumpy(
                native_targets(volume, spacing, zero_is_background=zero_is_background)
            )
            del volume
            cupy.get_default_memory_pool().free_all_blocks()
    else:
        targets = native_targets(ids, spacing, zero_is_background=zero_is_background)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    with h5py.File(partial, "w") as f:
        chunks = (1, *(min(n, c) for n, c in zip(ids.shape, (16, 128, 128), strict=True)))
        stored = f.create_dataset("targets", data=targets, chunks=chunks, compression="lzf")
        for name, value in key.items():
            stored.attrs[name] = value
    # A reader never sees a half-written file.
    os.replace(partial, destination)
    return destination


def stored_targets(cache, root, label, shape, spacing, zero_is_background):
    """Return the target file of these labels, None if there is none. Reject a stale one."""
    path = target_file(cache, label)
    if not path.is_file():
        return None
    key = _target_key(Path(root) / label, spacing, zero_is_background)
    with h5py.File(path, "r") as f:
        stored = f.get("targets")
        fresh = (
            isinstance(stored, h5py.Dataset)
            and stored.shape == (2, *shape)
            and stored.dtype == np.float16
            and all(np.array_equal(stored.attrs.get(name), value) for name, value in key.items())
        )
    if not fresh:
        raise ValueError(f"{path}: stale targets; rerun scripts/precompute_targets.py")
    return path
