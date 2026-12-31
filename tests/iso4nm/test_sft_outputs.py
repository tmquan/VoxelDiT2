"""TensorBoard comparisons and co-registered, opt-in segmentation export."""

from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import torch

from voxeldit2 import VoxelDiT2, inference
from voxeldit2.iso4nm.callbacks.tensorboard import log_segmentation
from voxeldit2.iso4nm.inference import predict_volume
from voxeldit2.iso4nm.transforms import FINE
from voxeldit2.iso4nm.transforms.preview import capture_segmentation


def test_segmentation_preview_keeps_mask_and_color_separate_from_valid_zero():
    fine = torch.zeros(2, 2, 8, 8, 8, requires_grad=True)
    native = torch.full((2, 2, 5, 5, 5), 0.25)
    target = torch.zeros_like(native)
    target[1, 1] = 1
    keep = torch.ones_like(native, dtype=torch.bool)
    keep[0] = False
    keep[1, :, 3, :, 2] = False  # central XY plane at 18 nm falls in native section 3
    raw = torch.ones(2, 1, 6, 6, 6)
    panel = capture_segmentation(raw, (6, 6, 6), fine, native, target, keep)
    _, image, strips = panel
    assert image.shape == (8, 24) and image.eq(255).all()
    assert strips.shape == (2, 4, 8, 24) and strips.dtype == torch.uint8
    assert strips.device.type == "cpu" and not strips.requires_grad
    assert strips[:, 0].eq(0).all() and strips[:, 1, 0, 0].eq(64).all()
    assert strips[0, 2].eq(0).all() and strips[1, 2, 0, 0] == 255
    assert strips[:, 3, 0, 0].eq(255).all()
    assert strips[:, 3, 0, 3].eq(0).all()  # ignored native column
    assert strips[:, 3, 0, 7].eq(0).all()  # partial native cell
    writer = Mock()
    log_segmentation(writer, 500, "val", "EM", panel, sample_step=500)
    calls = writer.add_image.call_args_list
    assert [call.args[0] for call in calls] == [
        "val/EM/instance_foreground",
        "val/EM/soft_distance_to_boundary",
    ]
    for call in calls:
        _, pixels, step = call.args
        assert step == 500 and pixels.dtype == np.uint8 and pixels.shape[-1] == 3
        assert np.any(np.all(pixels == (240, 88, 139), axis=-1))
    text = writer.add_text.call_args.args[1]
    assert all(label in text for label in ("XY", "XZ", "YZ", "Native mean", "Pink", "6 x 6 x 6"))
    assert capture_segmentation(raw, FINE, fine, native, target, torch.zeros_like(keep)) is None


def test_both_segmentation_images_are_logged_from_paired_crops_only(sft_cfg, tmp_path, events, fit):
    # The first validation view is unpaired, just as CREMI C+ sorts before C.
    with h5py.File(tmp_path / "EM/extra.h5", "w") as f:
        f["main"] = np.random.default_rng(2).integers(100, 200, (24, 24, 24), dtype=np.uint8)
    sft_cfg["data"]["datasets"]["EM"]["val"].append("extra.h5")
    sft_cfg["data"]["steps_per_epoch"] = 2
    fit(steps=3)
    log = events()
    for stage in ("train", "val"):
        for tag in ("input_above_prediction", "instance_foreground", "soft_distance_to_boundary"):
            images = log.Images(f"{stage}/EM/{tag}")
            assert [im.step for im in images] == [2, 3]
        assert len(log.Tensors(f"{stage}/EM/segmentation_legend/text_summary")) == 2
    for metric in ("foreground_dice", "medial_mae", "foreground_loss", "medial_loss"):
        assert [s.step for s in log.Scalars(f"val/EM/{metric}")] == [2, 3]
    losses = [s.value for s in log.Scalars("val/mean_segmentation_loss")]
    expected = [
        (b.value + m.value) / 2
        for b, m in zip(
            log.Scalars("val/foreground_loss"), log.Scalars("val/medial_loss"), strict=True
        )
    ]
    assert losses == pytest.approx(expected)


def test_joint_export_preserves_main_and_uses_uncorrected_t1_scores(
    tiny_grids, tmp_path, monkeypatch
):
    src, plain, joint = (tmp_path / name for name in ("em.h5", "plain.h5", "joint.h5"))
    with h5py.File(src, "w") as f:
        raw = f.create_dataset("main", data=np.full((5, 12, 11), 102, dtype=np.uint8))
        raw.attrs["origin_zyx_nm"] = (123, 45, 67)
        raw.attrs["resolution_zyx_nm"] = (30, 6, 6)
    model = VoxelDiT2(4, 16, 1, 2, segmentation=True)
    calls = []

    def predict(x, t, spacing, *, return_segmentation=False):
        if return_segmentation:
            calls.append(t)
            logits = torch.cat((torch.full_like(x, -2), torch.full_like(x, 2)), dim=1)
            return x, logits
        return x

    monkeypatch.setattr(model, "forward", predict)
    predict_volume(model, src, plain, 16, steps=3)
    assert not calls
    predict_volume(model, src, joint, 16, steps=3, segmentation=True)
    assert len(calls) > 1 and set(calls) == {1}
    with h5py.File(plain, "r") as a, h5py.File(joint, "r") as b:
        assert set(a) == {"main"} and set(b) == {"main", "foreground", "medial"}
        np.testing.assert_array_equal(a["main"][:], b["main"][:])
        for key, value in (("foreground", 30), ("medial", 225)):
            ds = b[key]
            assert ds.dtype == np.uint8 and ds.shape == b["main"].shape == (38, 18, 17)
            assert ds.attrs["complete"] and not ds.attrs["measurement_consistency"]
            assert ds.attrs["score_scale"] == 1 / 255
            assert tuple(ds.attrs["resolution_zyx_nm"]) == FINE
            assert tuple(ds.attrs["origin_zyx_nm"]) == (123, 45, 67)
            np.testing.assert_array_equal(ds[:], value)


def test_export_refuses_missing_heads_nonfinite_scores_and_insufficient_space(
    tiny_grids, tmp_path, monkeypatch
):
    src, dst = tmp_path / "em.h5", tmp_path / "joint.h5"
    with h5py.File(src, "w") as f:
        f["main"] = np.full((16, 16, 16), 91, dtype=np.uint8)
    with pytest.raises(ValueError, match="SFT"):
        predict_volume(VoxelDiT2(4, 16, 1, 2), src, dst, 16, FINE, segmentation=True)
    model = VoxelDiT2(4, 16, 1, 2, segmentation=True)
    with monkeypatch.context() as patch:
        patch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=2**20 + 2 * 16**3))
        with pytest.raises(OSError, match="available"):
            predict_volume(model, src, dst, 16, FINE, segmentation=True)
    with torch.no_grad():
        model.segmentation_heads["medial"].bias.fill_(torch.inf)
    with pytest.raises(FloatingPointError, match="segmentation"):
        predict_volume(model, src, dst, 16, FINE, segmentation=True)
    assert list(tmp_path.iterdir()) == [src]


def test_segmentation_switch_uses_the_sft_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["inference", "source.h5", "output.h5", "--segmentation"])
    run = tmp_path / "outputs/sft_lightning"
    run.mkdir(parents=True)
    (run / "best.ckpt").touch()
    model = Mock()
    load, export = Mock(return_value=(model, 480)), Mock()
    monkeypatch.setattr(inference, "load_model", load)
    monkeypatch.setattr(inference, "predict_volume", export)
    inference.main()
    assert load.call_args.args[0].resolve() == run / "best.ckpt"
    assert export.call_args.kwargs["segmentation"]
