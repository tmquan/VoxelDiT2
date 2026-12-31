"""Native instance supervision. A negative target means unknown, not a negative example."""

import math
from pathlib import Path

import h5py
import numpy as np

HALO_NM = 128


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


def _components(labels):
    import cc3d

    # cc3d's sparse-row fast path converts IDs to a signed C long. Remap only
    # out-of-range IDs' crops, preserving equality and reserving zero for background.
    if labels.dtype == np.uint64 and int(labels.max()) > np.iinfo(np.int64).max:
        ids, inverse = np.unique(labels, return_inverse=True)
        labels = inverse.reshape(labels.shape).astype(np.uint32)
        labels += int(ids[0] != 0)
    return cc3d.connected_components(labels, connectivity=6, return_N=True)


def native_targets(ids, spacing, *, zero_is_background=False):
    """Return foreground and normalized distance on the original, unrotated ZYX grid.

    Foreground is one inside an instance and zero on its boundary and on known
    background. The boundary is every instance voxel with a face neighbor of a
    different known ID. Over known IDs it equals ``skimage.segmentation.
    find_boundaries(ids, connectivity=1, mode="inner", background=0)``.
    """
    from scipy.ndimage import distance_transform_edt

    # Never cast large instance IDs through floating point. Unsigned all-ones is void.
    known = ids >= 0 if ids.dtype.kind == "i" else ids != np.iinfo(ids.dtype).max
    if not zero_is_background:
        known &= ids != 0
    support = known.copy()
    boundary = np.zeros_like(known)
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
    targets = np.full((2, *ids.shape), -1, dtype=np.float16)
    targets[0, support] = foreground[support]
    if zero_is_background:
        targets[1, support & (ids == 0)] = 0
    if not boundary.any():
        return targets

    components, count = _components(np.where(known, ids, 0))
    # A path to another component must cross our own marked face first. One EDT
    # therefore suffices; discard distances whose nearest seed is an unknown interface.
    distance, nearest = distance_transform_edt(
        support & ~boundary, sampling=spacing, return_indices=True
    )
    supported = support & (components != 0) & support[tuple(nearest)]
    distance[~supported] = 0
    peaks = np.zeros(count + 1, dtype=distance.dtype)
    np.maximum.at(peaks, components, distance)
    scale = peaks[components]
    np.divide(distance, scale, out=targets[1], where=supported & (scale > 0))
    return targets


def read_targets(labels, region, spacing, exclude_z, zero_is_background):
    """Normalize visible components with a physical halo, never crossing the held-out split."""
    bounds = [(0, n) for n in labels.shape]
    if exclude_z:
        lo, hi = exclude_z
        bounds[0] = (0, lo) if region[0].stop <= lo else (hi, labels.shape[0])
    expanded, core = [], []
    for part, pitch, (lo, hi) in zip(region, spacing, bounds, strict=True):
        margin = math.ceil(HALO_NM / pitch)
        start = max(lo, part.start - margin)
        expanded.append(slice(start, min(hi, part.stop + margin)))
        core.append(slice(part.start - start, part.stop - start))
    targets = native_targets(
        labels[tuple(expanded)], spacing, zero_is_background=zero_is_background
    )
    return targets[(slice(None), *core)].copy()
