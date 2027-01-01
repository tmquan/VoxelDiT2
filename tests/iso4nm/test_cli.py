"""LightningCLI validation, linked arguments and read-only preflight."""

from pathlib import Path
from unittest.mock import Mock

import h5py
import pytest
import torch
import yaml

from scripts.split_fibsem import split_fibsem
from voxeldit2.iso4nm.datasets import Crops, JointDataModule
from voxeldit2.iso4nm.modules import VoxelDiT2Module
from voxeldit2.iso4nm.transforms import native_shape
from voxeldit2.train import main

CONFIG = "configs/iso4nm_joint_scratch.yaml"


@pytest.mark.parametrize(
    "override",
    [
        "model.init=weights.ckpt",
        "model.segmentation=false",
        "model.segmentation_warmup=100",
        "trainer.max_steps=true",
        "trainer.num_sanity_val_steps=-1",
        "trainer.num_sanity_val_steps=1.5",
        "trainer.num_sanity_val_steps=true",
        "trainer.use_distributed_sampler=true",
        "trainer.accumulate_grad_batches=2",
        "trainer.gradient_clip_val=-1",
        "trainer.gradient_clip_val=.nan",
        "trainer.limit_val_batches=0",
        "trainer.val_check_interval=1",
        "trainer.overfit_batches=1",
        "model.val_diffusion_steps=0",
        "model.val_diffusion_steps=1.5",
        "model.val_diffusion_steps=true",
        "model.rotation_every=0",
        "model.rotation_every=true",
        "model.rotation_weight=-0.1",
        "model.rotation_weight=.inf",
        "model.patch_halo=-1",
        "model.patch_halo=9",
        "model.patch_halo=0.5",
        "model.spatial_refinement=1",
        "model.shift_every=0",
        "model.reconstruction_shift_weight=.inf",
        "model.foreground_shift_weight=.nan",
        "model.medial_shift_weight=-0.1",
        "model.mse_weight=.inf",
        "model.mae_weight=-0.1",
        "model.reconstruction_seam_weight=.nan",
        "model.section_dropout=true",
        "model.section_dropout=1.1",
        "model.section_dropout=.nan",
        "model.lr=.nan",
        "model.lr=.inf",
        "data.workers=0.5",
        "data.batch_size=0",
        "data.steps_per_epoch=0",
        "model.ar=1",
        "model.depth=-1",
        "model.patch=0",
    ],
)
def test_invalid_training_override_is_rejected(override, monkeypatch):
    monkeypatch.setattr("voxeldit2.train.check_inputs", lambda *_: pytest.fail("Reached preflight"))
    with pytest.raises((ValueError, SystemExit)) as error:
        main(["fit", "-c", CONFIG, "--check", f"--{override}"])
    if isinstance(error.value, SystemExit):
        assert error.value.code != 0


def test_no_label_pairs_is_an_input_error(cfg, tmp_path):
    cfg["data"]["label_pairs"] = []
    with pytest.raises(ValueError, match="label_pairs"):
        main({"fit": {**cfg, "check": True}})
    assert not (tmp_path / "run").exists()


def test_invalid_attention_heads_fail_before_preflight():
    with pytest.raises(ValueError, match="at least 8"):
        main(
            [
                "fit",
                "-c",
                CONFIG,
                "--check",
                "--model.width=16",
                "--model.heads=4",
            ]
        )


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize(
    "overrides,side,token_counts",
    [([], 480, [8**3, 15**3, 30**3]), (["--model.crop=240"], 240, [4**3, 8**3, 15**3])],
)
def test_isotropic_grids_and_patch_counts(overrides, side, token_counts, batch_size, monkeypatch):
    check = Mock()
    monkeypatch.setattr("voxeldit2.train.check_inputs", check)
    with pytest.raises(SystemExit) as exit_info:
        main(["fit", "-c", CONFIG, "--check", *overrides, f"--data.batch_size={batch_size}"])
    assert exit_info.value.code == 0
    module, data = check.call_args.args
    assert isinstance(module, VoxelDiT2Module) and module.automatic_optimization
    assert isinstance(data, JointDataModule)
    assert (
        data.hparams.crop == module.hparams.crop == side and data.hparams.batch_size == batch_size
    )
    assert data.hparams.seed == module.hparams.seed == 42
    assert data.hparams.steps_per_epoch == 500 and module.hparams.val_diffusion_steps == 1
    declared = yaml.safe_load(Path(CONFIG).read_text())["model"]
    for key in ("mse_weight", "mae_weight", "reconstruction_seam_weight", "rotation_weight"):
        assert module.hparams[key] == declared[key]
    for spacing, shape in (
        ((30, 6, 6), (side * 2 // 15, side * 2 // 3, side * 2 // 3)),
        ((40, 4, 4), (side // 10, side, side)),
        ((40, 8, 8), (side // 10, side // 2, side // 2)),
    ):
        assert native_shape(side, spacing) == native_shape(side, spacing, cover=False) == shape
    # Exercise full H/16 shapes without allocating the volumes in CI.
    with torch.device("meta"):
        model = module.model.eval()
        lengths = []
        model.embed.register_forward_hook(lambda _, args, out: lengths.append(out.size(1)))
        x = torch.empty(batch_size, 1, side, side, side)
        assert module(x, 1.0, (30, 6, 6)).shape == x.shape
        assert lengths == token_counts


def test_fibsem_config_uses_disjoint_virtual_views(tmp_path):
    sources = {
        "jrc_mus-cortex-3": ("jrc_mus-cortex-3.h5", (5910, 6395, 6351)),
        "jrc_fly-fsb-1": ("jrc_fly-fsb-1_center_6144.h5", (6144, 6144, 6144)),
    }
    for name, (filename, shape) in sources.items():
        folder = tmp_path / "FIB-SEM" / name
        folder.mkdir(parents=True)
        with h5py.File(folder / filename, "x") as f:
            # Only allocate the chunks containing split-boundary sentinels.
            main = f.create_dataset("main", shape, "u1", chunks=(32, 32, 32))
            main.attrs["resolution_zyx_nm"] = (4, 4, 4)
            if name == "jrc_fly-fsb-1":
                main.attrs["cropped_region_offset_zyx"] = (2566, 3978, 2628)
                main.attrs["cropped_region_shape_zyx"] = shape
                main.attrs["origin_zyx_nm"] = (10264, 15912, 10512)
            main[[0, 4607, 4608, 5119, 5120, shape[0] - 1], 0, 0] = [11, 12, 13, 14, 15, 16]
        split_fibsem(folder)

    spec = yaml.safe_load(Path(CONFIG).read_text())["data"]["datasets"]["FIB-SEM"]
    data = dict(data_root=tmp_path, datasets={"FIB-SEM": spec}, crop=480, seed=42, batch_size=2)
    for split in ("train", "val"):
        dataset = Crops(data, training=split == "train")
        assert set(dataset.manifest) == {f"FIB-SEM/{name}/{split}.h5" for name in sources}
        for name, (_, shape) in sources.items():
            start, stop = (0, 4608) if split == "train" else (5120, shape[0])
            with h5py.File(tmp_path / "FIB-SEM" / name / f"{split}.h5", "r") as f:
                view = f["main"]
                assert view.is_virtual and view.id.get_storage_size() == 0
                assert view.shape == (stop - start, *shape[1:])
                assert tuple(view.attrs["source_z_range"]) == (start, stop)
                bounds = [11, 12] if split == "train" else [15, 16]
                assert view[[0, len(view) - 1], 0, 0].tolist() == bounds
                if name == "jrc_fly-fsb-1":
                    offset = (2566 + start, 3978, 2628)
                    assert tuple(view.attrs["cropped_region_offset_zyx"]) == offset
                    assert tuple(view.attrs["cropped_region_shape_zyx"]) == view.shape
                    assert tuple(view.attrs["origin_zyx_nm"]) == tuple(v * 4 for v in offset)


@pytest.mark.parametrize("split", ["train", "val"])
def test_check_rejects_blank_inputs_before_a_run(cfg, tmp_path, split):
    with h5py.File(tmp_path / "EM" / f"{split}.h5", "r+") as f:
        f["main"][:] = 0
    with pytest.raises(ValueError, match="nonblank tissue"):
        main({"fit": {**cfg, "check": True}})
    assert not (tmp_path / "run").exists()


def test_nonempty_directory_and_non_native_files_are_rejected(cfg, tmp_path, fit):
    run = tmp_path / "run"
    run.mkdir()
    (run / "last.pt").write_bytes(b"previous run")
    with pytest.raises(FileExistsError):
        fit()
    with pytest.raises(ValueError, match="native joint"):
        main({"fit": {**cfg, "ckpt_path": str(run / "last.pt")}})
    assert {p.name: p.read_bytes() for p in run.iterdir()} == {"last.pt": b"previous run"}


def test_fast_dev_run_cannot_overwrite_existing_checkpoint(cfg, tmp_path, fit):
    run = tmp_path / "run"
    run.mkdir()
    (run / "last.ckpt").write_bytes(b"existing")
    cfg["trainer"]["fast_dev_run"] = True
    fit()
    assert {p.name: p.read_bytes() for p in run.iterdir()} == {"last.ckpt": b"existing"}
