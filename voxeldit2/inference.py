"""Stream a raw HDF5 volume onto a 4 nm grid, writing each tile's central region once."""

import argparse
from pathlib import Path

import torch

from .iso4nm.inference import predict_volume
from .iso4nm.models import VoxelDiT2, validate_crop
from .iso4nm.modules import VoxelDiT2CPTModule


def load_model(path):
    """Native checkpoints are self-contained. Legacy .pt files are read-only inputs."""
    if path.suffix == ".pt":
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        cfg = state["config"]
        validate_crop(cfg["crop"], cfg["model"]["patch"], cfg["model"]["ar"])
        model = VoxelDiT2(**cfg["model"])
        model.load_state_dict(state["model"])
        return model, cfg["crop"]
    module = VoxelDiT2CPTModule.load_from_checkpoint(path, map_location="cpu", weights_only=True)
    return module.model, module.hparams.crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Defaults to best.ckpt then last.ckpt in the CPT or SFT run directory.",
    )
    parser.add_argument(
        "--segmentation",
        action="store_true",
        help="Export 4 nm foreground and medial scores alongside main. Requires an SFT checkpoint.",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="Native pitch in nm; required for files without spacing attributes",
    )
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    run = "sft_lightning" if args.segmentation else "cpt_lightning"
    best = Path("outputs") / run / "best.ckpt"
    checkpoint = args.checkpoint or (best if best.is_file() else best.with_name("last.ckpt"))
    model, crop = load_model(checkpoint)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    predict_volume(
        model,
        args.source,
        args.destination,
        crop,
        args.spacing,
        args.steps,
        segmentation=args.segmentation,
    )


if __name__ == "__main__":
    main()
