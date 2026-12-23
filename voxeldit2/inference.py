"""Stream a raw HDF5 volume onto a 4 nm grid, writing each tile's central region once."""

import argparse
from pathlib import Path

import torch

from .iso4nm.inference import predict_volume
from .iso4nm.models import VoxelDiT2, validate_crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, help="Defaults to outputs/cpt/best.pt, falling back to last.pt"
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
    best = Path("outputs/cpt/best.pt")
    checkpoint = args.checkpoint or (best if best.is_file() else best.with_name("last.pt"))
    ckpt = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    cfg = ckpt["config"]
    validate_crop(cfg["crop"], cfg["model"]["patch"], cfg["model"]["ar"])
    model = VoxelDiT2(**cfg["model"])
    model.load_state_dict(ckpt["model"])
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    predict_volume(model, args.source, args.destination, cfg["crop"], args.spacing, args.steps)


if __name__ == "__main__":
    main()
