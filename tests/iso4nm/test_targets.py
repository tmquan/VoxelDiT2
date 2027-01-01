"""Native-grid targets, registration, and shared sampling for the two segmentation heads."""

import importlib.util
import os
from itertools import product
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

from voxeldit2.iso4nm.datasets import Crops, JointDataModule
from voxeldit2.iso4nm.datasets.targets import (
    Labels,
    _local_thickness,
    native_targets,
    read_targets,
    target_file,
    write_target_file,
)
from voxeldit2.iso4nm.transforms import FINE


def _has_cucim():
    return all(importlib.util.find_spec(name) for name in ("cupy", "cucim"))


def test_joint_splits_only_pair_annotated_volumes():
    data = yaml.safe_load(Path("configs/iso4nm_joint_scratch.yaml").read_text())["data"]
    pairs = data["label_pairs"]
    mapping = {pair["raw"]: pair["label"] for pair in pairs}
    assert len(mapping) == len(set(mapping.values())) == len(pairs) == 17
    groups = data["datasets"]
    assert groups["SNEMI3D"]["exclude_z"] == [1049, 1305]
    train, val = (
        {f"{name}/{path}" for name, spec in groups.items() for path in spec[split]}
        for split in ("train", "val")
    )
    assert len(train) == 18 and len(val) == 7 and train.isdisjoint(val)
    assert len(train & mapping.keys()) == 13 and len(val & mapping.keys()) == 4
    assert not any("+" in path or "FIB-SEM" in path for path in mapping)
    assert mapping["SNEMI3D/AC4_cc_inputs.h5"] == "SNEMI3D/AC4_labels.h5"
    assert all(
        label == raw.replace("_volume.h5", "_v1300_segmentation.h5")
        for raw, label in mapping.items()
        if raw.startswith("MICRONS/")
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_both_faces_of_touching_uint64_ids_are_not_foreground(axis):
    ids = np.full((8, 8, 8), 2**63 + 7, dtype=np.uint64)
    ids.swapaxes(0, axis)[4:] += 1
    foreground, medial = native_targets(ids, FINE)
    assert (foreground == 0).sum() == 2 * 8**2 and foreground.sum() == 6 * 8**2
    assert not foreground.swapaxes(0, axis)[3:5].any()
    assert not medial[foreground == 0].any()
    assert medial.max() == 1


def test_component_peaks_are_independent_and_use_physical_distance():
    ids = np.zeros((7, 13, 21), np.int64)
    ids[1:6, 1:12, 1:12] = 42
    ids[1:6, 1:6, 13:18] = 42
    ids[2, 8, 13:19] = 21  # all boundary: zero in both targets
    foreground, medial = native_targets(ids, (12, 4, 4), zero_is_background=True)
    assert medial[3, 6, 6] == medial[3, 3, 15] == 1
    assert medial[2, 6, 6] == pytest.approx(12 / 20, abs=0.001)
    assert medial[3, 6, 2] == pytest.approx(4 / 20, abs=0.001)
    assert not foreground[2, 8, 13:19].any() and not medial[2, 8, 13:19].any()
    assert foreground[3, 6, 6] == 1  # instance interior
    assert foreground[0, 0, 0] == medial[0, 0, 0] == 0  # known background


def test_soft_distance_is_one_on_every_center_line_and_zero_off_the_foreground():
    ids = np.zeros((9, 21, 41), np.uint16)
    ids[1:8, 1:20, 1:20] = 7  # thick body
    ids[3:6, 9:12, 20:40] = 7  # thin branch of the same instance
    foreground, medial = native_targets(ids, FINE, zero_is_background=True)
    # A single maximum per instance would score the branch 4 nm / 12 nm.
    assert medial[4, 10, 10] == medial[4, 10, 30] == 1
    assert medial[4, 10, 3] == pytest.approx(8 / 12, abs=0.001)
    assert (foreground >= 0).all() and (medial[foreground == 0] == 0).all()
    assert (medial[foreground == 1] > 0).all() and medial.max() == 1


@pytest.mark.parametrize("spacing", [(4, 4, 4), (40, 4, 4), (30, 6, 6)])
def test_local_thickness_is_the_largest_covering_ball_between_the_tested_radii(spacing):
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    rng = np.random.default_rng(7)
    inside = gaussian_filter(rng.random((6, 28, 28)), (0.5, 3, 3)) > 0.5
    distance = distance_transform_edt(inside, sampling=spacing)
    radius = _local_thickness(distance, spacing, levels=9)
    # Brute force over every pair of voxels, on the same ladder of radii.
    points = np.argwhere(np.ones_like(inside)) * spacing
    apart = np.sqrt(np.square(points[:, None] - points[None]).sum(-1))
    depth = distance.ravel()
    ladder = np.geomspace(depth[depth > 0].min(), depth.max(), 9)
    floor, ceiling, expected = depth.copy(), np.full_like(depth, ladder[-1]), depth.copy()
    below, covered, reach = ladder[0], depth > 0, np.zeros_like(depth)
    for level in ladder[1:]:
        ahead = apart[:, depth >= level].min(1)
        reached = (ahead < level) & (depth > 0)
        lost = covered & ~reached
        slack, short = below - reach[lost], ahead[lost] - level
        trust = np.clip(1 - short / depth[lost], 0, 1)
        estimate = below + (level - below) * slack / (slack + short) * trust
        expected[lost] = np.maximum(expected[lost], estimate)
        floor[reached] = np.maximum(floor[reached], level)
        ceiling[reached] = ladder[-1]  # on a grid a larger ball can cover a voxel again
        ceiling[lost] = np.maximum(depth[lost], level)
        below, covered, reach = level, reached, ahead
    expected[covered] = ladder[-1]
    np.testing.assert_allclose(radius.ravel(), expected, rtol=1e-12)
    # Each thickness lies between the largest radius that covers the voxel and the next one.
    assert (radius.ravel() >= floor).all() and (radius.ravel() <= ceiling).all()
    assert (radius.ravel() > floor)[depth > 0].any()
    assert (radius >= distance).all() and radius.max() == distance.max()
    assert (radius[inside] > distance[inside]).any() and not radius[~inside].any()


def test_local_thickness_grows_steadily_where_the_instance_widens():
    from scipy.ndimage import distance_transform_edt

    y, x = np.mgrid[:81, :200]
    inside = np.repeat((np.abs(y - 40) < 4 + 0.15 * x)[None], 3, 0)  # a wedge
    inside[:, :, [0, -1]] = False
    distance = distance_transform_edt(inside, sampling=FINE)
    fine = _local_thickness(distance, FINE, levels=400)
    coarse = _local_thickness(distance, FINE, levels=24)
    # The ladder alone rounds each thickness down to a tested radius and steps between them.
    ladder = np.geomspace(distance[inside].min(), distance.max(), 24)
    stepped = np.maximum(distance, ladder[np.searchsorted(ladder, fine, side="right") - 1])
    error, baseline = np.abs(coarse - fine)[inside], np.abs(stepped - fine)[inside]
    assert error.mean() < 0.75 * baseline.mean()
    along = slice(20, 180)
    jumps = np.abs(np.diff(coarse[1, 40, along])), np.abs(np.diff(stepped[1, 40, along]))
    assert jumps[0].max() < jumps[1].max() / 4


@pytest.mark.parametrize("zero_is_background", [False, True])
def test_targets_from_cucim_equal_targets_from_scipy(zero_is_background):
    cupy = pytest.importorskip("cupy")
    if not (torch.cuda.is_available() and _has_cucim()):
        pytest.skip("needs cuCIM and a CUDA device")
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(3)
    ids = (gaussian_filter(rng.random((12, 96, 96)), (0.6, 5, 5)) * 40).astype(np.uint16)
    if zero_is_background:
        ids[ids % 5 == 0] = 0
    for spacing in ((40, 4, 4), (30, 6, 6)):
        host = native_targets(ids, spacing, zero_is_background=zero_is_background)
        device = native_targets(cupy.asarray(ids), spacing, zero_is_background=zero_is_background)
        np.testing.assert_array_equal(cupy.asnumpy(device), host)
        assert (host[0] == 1).any() and (host[0] == 0).any() and host[1].max() == 1


def test_unknown_interfaces_are_not_negative_examples_or_distance_seeds():
    ids = np.ones((7, 7, 15), dtype=np.int64)
    ids[..., 10:] = 2
    ids[..., 2] = -1
    ids[..., 5] = 0
    foreground, medial = native_targets(ids, FINE)
    assert (foreground[..., 1:7] == -1).all()
    assert (medial[..., :7] == -1).all()
    assert (foreground[..., 9:11] == 0).all() and (foreground[..., [7, 8, 11]] == 1).all()
    assert (medial[..., -1] == 1).all()
    np.testing.assert_array_equal(native_targets(ids.astype(np.uint64), FINE), (foreground, medial))
    background, _ = native_targets(ids, FINE, zero_is_background=True)
    # Known background and the instance voxels facing it are both supervised zeros.
    assert (background[..., 4:7] == 0).all() and (background[..., 2] == -1).all()
    assert (background[..., 7:9] == 1).all()


def test_known_transition_is_preserved_even_when_other_faces_touch_void():
    ids = np.zeros((5, 5, 5), dtype=np.uint64)
    ids[2, 2, 1:3] = (2**63 + 1, 2**63 + 2)
    foreground, medial = native_targets(ids, FINE)
    assert (foreground == 0).sum() == 2 and (foreground[2, 2, 1:3] == 0).all()
    assert (foreground[ids == 0] == -1).all() and (medial[ids == 0] == -1).all()
    assert not medial[2, 2, 1:3].any()  # masked by the foreground


def test_foreground_excludes_skimage_inner_boundary_on_its_documented_example():
    # find_boundaries(labels, mode="inner") from the scikit-image 0.26 docstring.
    ids = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 5, 5, 5, 0, 0],
            [0, 0, 1, 1, 1, 5, 5, 5, 0, 0],
            [0, 0, 1, 1, 1, 5, 5, 5, 0, 0],
            [0, 0, 1, 1, 1, 5, 5, 5, 0, 0],
            [0, 0, 0, 0, 0, 5, 5, 5, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    inner = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 1, 0, 1, 0, 0],
            [0, 0, 1, 1, 1, 1, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=bool,
    )
    foreground, medial = native_targets(ids[None], FINE, zero_is_background=True)
    np.testing.assert_array_equal(foreground[0] == 1, (ids != 0) & ~inner)
    assert (foreground >= 0).all()  # background and boundary are supervised zeros
    assert (medial[0][ids == 0] == 0).all() and not medial[0][inner].any()
    # With zero unknown, only the transition between the two touching IDs is known.
    foreground, _ = native_targets(ids[None], FINE)
    touching = [[row, col] for row in (3, 4, 5) for col in (4, 5)]
    np.testing.assert_array_equal(np.argwhere(foreground[0] == 0), touching)
    assert (foreground[0, 4, [3, 6]] == 1).all() and (foreground[0][ids == 0] == -1).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_foreground_excludes_skimage_inner_boundary_on_random_volumes(seed):
    segmentation = pytest.importorskip("skimage.segmentation")
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 4, (6, 12, 14)).astype(np.int32)
    inner = segmentation.find_boundaries(ids, connectivity=1, mode="inner", background=0)
    foreground, _ = native_targets(ids, (30, 6, 6), zero_is_background=True)
    np.testing.assert_array_equal(foreground == 1, (ids != 0) & ~inner)
    assert (foreground >= 0).all()


def test_halo_normalizes_before_trimming_and_does_not_cross_holdout():
    ids = np.ones((120, 6, 6), dtype=np.uint16)
    ids[45:] = 2
    region = (slice(40, 44), slice(0, 6), slice(0, 6))
    foreground, medial = read_targets(ids, region, FINE, None, False)
    assert (foreground == 1).all()  # no artificial boundary at either face of the output
    # The expanded Z range is [8, 76), so the maximum distance on ID 1 is 36 cells.
    np.testing.assert_allclose(medial[:, 0, 0], np.arange(4, 0, -1) / 36, atol=0.001)
    foreground, medial = read_targets(ids, region, FINE, (44, 100), False)
    assert (foreground == 1).all() and (medial == -1).all()


def test_paired_retry_alignment_and_worker_transport(cfg, tmp_path):
    raw = np.broadcast_to(np.arange(100, 164, dtype=np.uint8)[:, None, None], (64, 16, 16)).copy()
    raw[12] = 0  # index 1 rejects z=10 and accepts z=28, then z=29
    ids = np.ones(raw.shape, np.uint64)
    ids[34:] = 2
    for filename, volume in (("EM/train.h5", raw), ("labels/train.h5", ids)):
        with h5py.File(tmp_path / filename, "w") as f:
            f["main"] = volume
    config = {**cfg["data"], "crop": 16, "seed": 42, "batch_size": 2}
    paired = Crops(config, True)
    unpaired = Crops({**config, "label_pairs": None}, True)
    for index in (1, 3, 4, 7):
        ref, batch = unpaired[index], paired[index]
        assert torch.equal(ref.raw, batch.raw) and ref.targets is None
        assert ref.spacing == batch.spacing and ref.observed == batch.observed
        assert ref.section_axes == batch.section_axes
        packed = paired.read_candidates(index)
        actual = paired.prepare(packed, "cpu").normalized()
        assert torch.equal(batch.targets, actual.targets)
        assert actual.targets.shape == (2, 2, 16, 16, 16)
        intensity = (actual.raw[:, 0] * 255).round()
        assert torch.equal(actual.targets[:, 0], (intensity != 133) & (intensity != 134))
        if index == 1:
            assert intensity.amin((1, 2, 3)).tolist() == [128, 129]
            assert not actual.targets[:, 1][actual.targets[:, 0] == 0].any()
    # Deferred labels give the same targets on the host and, with cuCIM, on a GPU.
    deferred = Crops({**config, "gpu_targets": True}, True)
    devices = ["cpu"] + ["cuda"] * (torch.cuda.is_available() and _has_cucim())
    for index, device in product((1, 3, 4, 7), devices):
        packed = deferred.read_candidates(index)
        assert all(isinstance(item, Labels) for item in packed.crop.targets)
        late = deferred.prepare(packed, device).normalized()
        assert torch.equal(late.targets.cpu(), paired[index].targets)
        assert torch.equal(late.raw.cpu(), paired[index].raw)


def test_stored_targets_are_crops_of_the_whole_volume_and_must_be_current(cfg, tmp_path):
    labels, cache = tmp_path / "labels/train.h5", tmp_path / "targets"
    data = {**cfg["data"], "crop": 16, "seed": 42, "batch_size": 2}
    path = write_target_file(labels, target_file(cache, "labels/train.h5"), FINE, False)
    with h5py.File(labels, "r") as f, h5py.File(path, "r") as g:
        whole = native_targets(f["main"][...], FINE, zero_is_background=False)
        np.testing.assert_array_equal(g["targets"][...], whole)
    live, stored = Crops(data, True), Crops({**data, "target_cache": str(cache)}, True)
    assert stored.manifest["EM/train.h5"]["label"]["targets"] == str(path)
    deferred = Crops({**data, "target_cache": str(cache), "gpu_targets": True}, True)
    for index in range(4):
        # The 128 nm halo covers this small volume, so both routes see the same instances.
        assert torch.equal(stored[index].targets, live[index].targets)
        assert torch.equal(stored[index].raw, live[index].raw)
        # Stored targets are read by the workers and never wait for the device.
        assert torch.is_tensor(deferred.read_candidates(index).crop.targets)
    # Validation has its own label volume, with nothing stored for it.
    assert (
        "targets"
        not in Crops({**data, "target_cache": str(cache)}, False).manifest["EM/val.h5"]["label"]
    )
    stat = labels.stat()
    os.utime(labels, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1))
    with pytest.raises(ValueError, match="stale targets"):
        Crops({**data, "target_cache": str(cache)}, True)


def test_preflight_retries_a_training_crop_that_misses_sparse_labels(cfg, monkeypatch):
    data = Crops(dict(cfg["data"], crop=16, seed=42), training=True)
    sample = data._samples
    attempts = []

    def sparse(*args):
        crops, entry = sample(*args)
        attempts.append(entry)
        if len(attempts) == 1:
            for target in crops[0][2:]:
                target.fill(-1)
        return crops, entry

    monkeypatch.setattr(data, "_samples", sparse)
    data.check_crops()
    assert len(attempts) == 2 and attempts[0] is attempts[1]


@pytest.mark.parametrize(
    "fault", ["shape", "float", "spacing", "axes", "origin", "alias", "typo", "empty"]
)
def test_pair_checks_reject_incompatible_or_unusable_labels(cfg, tmp_path, fault):
    data = cfg["data"]
    file = tmp_path / "labels/train.h5"
    if fault == "typo":
        data["label_pairs"][0]["raw"] = "EM/oops.h5"
    elif fault == "alias":
        file.unlink()
        file.hardlink_to(tmp_path / "labels/val.h5")
    elif fault in ("shape", "float"):
        with h5py.File(file, "w") as f:
            f.create_dataset(
                "main", (23 if fault == "shape" else 24, 24, 24), "f4" if fault == "float" else "u4"
            )
    elif fault == "origin":
        with h5py.File(tmp_path / "EM/train.h5", "r+") as f:
            f["main"].attrs["origin_zyx_nm"] = (0, 0, 0)
        with h5py.File(file, "r+") as f:
            f["main"].attrs["origin_zyx_nm"] = (1, 0, 0)
    else:
        with h5py.File(file, "r+") as f:
            if fault == "spacing":
                f["main"].attrs["resolution_zyx_nm"] = (40, 4, 4)
            elif fault == "axes":
                f["main"].attrs["axes"] = "XYZ"
            else:
                f["main"][:] = 0
    with pytest.raises(ValueError, match=r"(?i)label|integer main"):
        JointDataModule(**data, crop=16, seed=42).check_inputs()
