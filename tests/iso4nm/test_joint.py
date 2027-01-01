"""Fresh joint fits, native checkpoints and mixed supervision."""

from copy import deepcopy
from pathlib import Path

import h5py
import pytest
import torch

from voxeldit2.inference import load_model
from voxeldit2.iso4nm.callbacks.checkpoint import AtomicCheckpointIO
from voxeldit2.iso4nm.metrics import MONITOR, RECONSTRUCTION_MAE


def test_joint_run_saves_both_heads_and_resumes_its_own_optimizer(cfg, tmp_path, fit, events):
    cfg["data"]["steps_per_epoch"] = 1
    fit(steps=2)
    run = tmp_path / "run"
    state = torch.load(run / "last.ckpt", weights_only=True)
    assert state["global_step"] == state["schedule_steps"] == 2
    assert all(slot["step"] == 2 for slot in state["optimizer_states"][0]["state"].values())
    assert state["JointDataModule"]["train"][0][1]["label"]["path"] == "labels/train.h5"
    ranking = torch.load(run / "best.ckpt", weights_only=True)["best_checkpoint"]
    scores = events().Scalars(MONITOR)
    assert ranking["monitor"] == MONITOR
    assert ranking["best_model_score"] == pytest.approx(min(event.value for event in scores))
    assert [event.step for event in scores] == [1, 2]
    assert events().Scalars(RECONSTRUCTION_MAE)
    assert fit(steps=3, resume=True).trainer.global_step == 3
    network, side = load_model(run / "best.ckpt")
    assert side == 16 and tuple(network.segmentation_heads) == ("foreground", "medial")
    assert all(p.device.type == "cpu" for p in network.parameters())


@pytest.mark.parametrize("fault", ["pairs", "target_policy", "head_weight"])
def test_joint_resume_rejects_changed_supervision(cfg, tmp_path, fit, fault):
    fit()
    if fault == "pairs":
        first, second = cfg["data"]["label_pairs"]
        first["label"], second["label"] = second["label"], first["label"]
    elif fault == "target_policy":
        cfg["data"]["datasets"]["EM"]["zero_is_background"] = True
    else:
        cfg["model"]["medial_weight"] = 0.01
    checkpoint = tmp_path / "run" / "last.ckpt"
    saved = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="Resume config changed|Changed input manifest"):
        fit(steps=2, resume=True)
    assert checkpoint.read_bytes() == saved


@pytest.mark.parametrize("fault", ["head", "shape", "extra"])
def test_export_requires_the_complete_joint_state_dict(tmp_path, fit, fault):
    fit()
    checkpoint = tmp_path / "run" / "best.ckpt"
    state = torch.load(checkpoint, weights_only=True)
    weights = state["state_dict"]
    if fault == "head":
        del weights["model.segmentation_heads.medial.weight"]
    elif fault == "shape":
        weights["model.embed.weight"] = weights["model.embed.weight"][:, :64]
    else:
        weights["model.extra"] = torch.ones(1)
    torch.save(state, checkpoint)
    before = checkpoint.read_bytes()
    with pytest.raises(RuntimeError, match="state_dict"):
        load_model(checkpoint)
    assert checkpoint.read_bytes() == before


@pytest.mark.parametrize("extra", [True, False])
def test_inference_cannot_infer_missing_or_ignore_unknown_model_settings(tmp_path, fit, extra):
    fit()
    checkpoint = tmp_path / "run" / "best.ckpt"
    state = torch.load(checkpoint, weights_only=True)
    if extra:
        state["hyper_parameters"]["unknown_setting"] = True
    else:
        del state["hyper_parameters"]["spatial_refinement"]
    torch.save(state, checkpoint)
    with pytest.raises(ValueError, match="joint checkpoint hyperparameters"):
        load_model(checkpoint)


@pytest.mark.parametrize("overlap", [False, True])
def test_resume_exactly_replays_unpaired_and_paired_batches(
    cfg, fit, events, tmp_path, monkeypatch, overlap
):
    if not overlap:
        cfg["model"].update(
            patch_halo=0,
            spatial_refinement=False,
            reconstruction_shift_weight=0.0,
            foreground_shift_weight=0.0,
            medial_shift_weight=0.0,
        )
    folder = tmp_path / "Unpaired"
    folder.mkdir()
    for split in ("train", "val"):
        with (
            h5py.File(tmp_path / f"EM/{split}.h5", "r") as source,
            h5py.File(folder / f"{split}.h5", "w") as target,
        ):
            target["main"] = source["main"][:]
    spec = cfg["data"]["datasets"]
    spec["Unpaired"] = deepcopy(spec["EM"])
    cfg["trainer"].update(max_steps=6, log_every_n_steps=1)
    cfg["data"]["steps_per_epoch"] = 4
    cfg["save_every"] = 2
    fit()
    reference = torch.load(tmp_path / "run" / "last.ckpt", weights_only=True)
    root = tmp_path / "interrupted"
    cfg["trainer"]["default_root_dir"] = str(root)
    original = AtomicCheckpointIO.save_checkpoint

    def stop(self, state, path, **kwargs):
        original(self, state, path, **kwargs)
        if state["global_step"] == 2 and Path(path).name == "last.ckpt":
            raise InterruptedError("test pause")

    with monkeypatch.context() as patch:
        patch.setattr(AtomicCheckpointIO, "save_checkpoint", stop)
        with pytest.raises(InterruptedError, match="test pause"):
            fit()
    fit(resume=True)
    actual = torch.load(root / "last.ckpt", weights_only=True)
    for key in ("state_dict", "optimizer_states", "lr_schedulers"):
        torch.testing.assert_close(actual[key], reference[key], atol=0, rtol=0)
    log = events()
    # Seed 42 draws paired images only at updates 2 and 6. No fake unlabeled scores.
    assert sorted(x.step for x in log.Scalars("train/foreground_loss")) == [2, 6]
    assert sorted(x.step for x in log.Scalars("train/medial_mae")) == [2, 6]
    if overlap:
        for name in ("reconstruction", "foreground", "medial"):
            assert sorted(x.step for x in log.Scalars(f"train/{name}_shift_mae")) == [2, 6]
        assert [x.step for x in log.Scalars("train/rotation_mae")] == [4]
        model, side = load_model(root / "best.ckpt")
        assert model.patch_halo == 1 and model.refiner is not None and side == 16
    else:
        assert not any(k.endswith("_shift_mae") for k in log.Tags()["scalars"])
    assert not any(k.startswith("val/Unpaired/foreground") for k in log.Tags()["scalars"])
    assert log.Scalars("val/Unpaired/corrected/mae")
    for metric in ("foreground_loss", "medial_loss", "foreground_dice", "medial_mae"):
        assert [s.value for s in log.Scalars(f"val/{metric}")] == [
            s.value for s in log.Scalars(f"val/EM/{metric}")
        ]


def test_no_medial_support_cannot_win_a_checkpoint(tmp_path, fit):
    with h5py.File(tmp_path / "labels/val.h5", "r+") as f:
        f["main"][:] = 1
    with pytest.raises(ValueError, match="supported foreground and medial"):
        fit()
    assert not (tmp_path / "run/best.ckpt").exists()
