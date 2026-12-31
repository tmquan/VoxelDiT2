"""Lightning contracts for mixed supervision and separate fine-tuning checkpoints."""

from copy import deepcopy
from pathlib import Path

import h5py
import pytest
import torch

from voxeldit2.inference import load_model
from voxeldit2.iso4nm.callbacks.checkpoint import AtomicCheckpointIO
from voxeldit2.iso4nm.metrics import MONITOR, SFT_MONITOR
from voxeldit2.iso4nm.modules import VoxelDiT2CPTModule
from voxeldit2.train import main


def test_fresh_sft_initializes_before_sanity_and_resume_needs_no_cpt(
    sft_cfg, tmp_path, fit, events, monkeypatch
):
    cpt = deepcopy(sft_cfg)
    cpt["data"].pop("label_pairs")
    cpt["model"].pop("segmentation")
    cpt["trainer"]["default_root_dir"] = str(tmp_path / "cpt")
    main({"fit": cpt})
    source = tmp_path / "cpt" / "best.ckpt"
    pretrained = torch.load(source, weights_only=True)
    original = VoxelDiT2CPTModule.validation_step
    checked = []

    def validate(self, batch, batch_idx):
        if self.trainer.sanity_checking and not self.trainer.ckpt_path:
            checked.append(self.global_step)
            for key, param in pretrained["state_dict"].items():
                assert torch.equal(self.state_dict()[key], param)
        return original(self, batch, batch_idx)

    monkeypatch.setattr(VoxelDiT2CPTModule, "validation_step", validate)
    sft_cfg["model"].update(init=str(source), lr=1e-5)
    sft_cfg["data"]["steps_per_epoch"] = 1
    fit(steps=2)
    assert checked == [0]
    run = tmp_path / "run"
    state = torch.load(run / "last.ckpt", weights_only=True)
    assert state["global_step"] == state["schedule_steps"] == 2
    assert all(slot["step"] == 2 for slot in state["optimizer_states"][0]["state"].values())
    assert state["CPTDataModule"]["train"][0][1]["label"]["path"] == "labels/train.h5"
    ranking = torch.load(run / "best.ckpt", weights_only=True)["best_checkpoint"]
    scores = events().Scalars(SFT_MONITOR)
    assert ranking["monitor"] == SFT_MONITOR
    assert ranking["best_model_score"] == pytest.approx(min(event.value for event in scores))
    assert [event.step for event in scores] == [1, 2]
    assert events().Scalars(MONITOR)
    source.rename(tmp_path / "unavailable.ckpt")
    assert fit(steps=3, resume=True).trainer.global_step == 3
    network, side = load_model(run / "best.ckpt")
    assert side == 16 and tuple(network.segmentation_heads) == ("foreground", "medial")


@pytest.mark.parametrize("fault", ["pairs", "target_policy", "head_weight"])
def test_joint_resume_rejects_changed_supervision(sft_cfg, tmp_path, fit, fault):
    fit()
    if fault == "pairs":
        first, second = sft_cfg["data"]["label_pairs"]
        first["label"], second["label"] = second["label"], first["label"]
    elif fault == "target_policy":
        sft_cfg["data"]["datasets"]["EM"]["zero_is_background"] = True
    else:
        sft_cfg["model"]["medial_weight"] = 0.01
    checkpoint = tmp_path / "run" / "last.ckpt"
    saved = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="Resume config changed|Changed input manifest"):
        fit(steps=2, resume=True)
    assert checkpoint.read_bytes() == saved


def test_mixed_sft_resume_exactly_replays_unpaired_and_paired_batches(
    sft_cfg, fit, events, tmp_path, monkeypatch
):
    folder = tmp_path / "Unpaired"
    folder.mkdir()
    for split in ("train", "val"):
        with (
            h5py.File(tmp_path / f"EM/{split}.h5", "r") as source,
            h5py.File(folder / f"{split}.h5", "w") as target,
        ):
            target["main"] = source["main"][:]
    spec = sft_cfg["data"]["datasets"]
    spec["Unpaired"] = deepcopy(spec["EM"])
    sft_cfg["trainer"].update(max_steps=6, log_every_n_steps=1)
    sft_cfg["data"]["steps_per_epoch"] = 4
    sft_cfg["save_every"] = 2
    fit()
    reference = torch.load(tmp_path / "run" / "last.ckpt", weights_only=True)
    root = tmp_path / "interrupted"
    sft_cfg["trainer"]["default_root_dir"] = str(root)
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
    assert not any(k.startswith("val/Unpaired/foreground") for k in log.Tags()["scalars"])
    assert log.Scalars("val/Unpaired/corrected/mae")
    for metric in ("foreground_loss", "medial_loss", "foreground_dice", "medial_mae"):
        assert [s.value for s in log.Scalars(f"val/{metric}")] == [
            s.value for s in log.Scalars(f"val/EM/{metric}")
        ]


def test_no_medial_support_cannot_win_a_checkpoint(sft_cfg, tmp_path, fit):
    with h5py.File(tmp_path / "labels/val.h5", "r+") as f:
        f["main"][:] = 1
    with pytest.raises(ValueError, match="supported foreground and medial"):
        fit()
    assert not (tmp_path / "run/best.ckpt").exists()
