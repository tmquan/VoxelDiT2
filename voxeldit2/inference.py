"""Stream a raw HDF5 volume onto a 4 nm grid, writing each tile's central region once."""

import argparse
from pathlib import Path

import torch

from .iso4nm import DEFAULT_ROOT
from .iso4nm.callbacks.checkpoint import AtomicCheckpointIO
from .iso4nm.inference import predict_volume
from .iso4nm.modules import VoxelDiT2Module


def load_model(path):
    """Load the complete joint model regardless of which fields will be exported."""
    state = AtomicCheckpointIO().load_checkpoint(Path(path).expanduser())
    # Bind the mapped weights directly without allocating a second model or reading AdamW slots.
    with torch.device("meta"):
        try:
            module = VoxelDiT2Module(**state["hyper_parameters"])
        except TypeError as exc:
            raise ValueError("Expected the current joint checkpoint hyperparameters") from exc
    module.on_load_checkpoint(state)
    module.load_state_dict(state["state_dict"], strict=True, assign=True)
    return module.model, module.hparams.crop


def add_prediction_arguments(parser):
    parser.add_argument(
        "--origins",
        type=int,
        choices=(1, 4),
        default=1,
        help="Validation/export: average aligned patch origins before measurement correction.",
    )
    parser.add_argument(
        "--smooth-correction",
        action="store_true",
        help="Validation/export: interpolate residuals three times before the final correction.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=f"Defaults to best.ckpt then last.ckpt in {DEFAULT_ROOT}.",
    )
    parser.add_argument(
        "--segmentation",
        action="store_true",
        help="Export 4 nm foreground and medial scores alongside main.",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="Native pitch in nm; required for files without spacing attributes",
    )
    parser.add_argument("--steps", type=int, default=1)
    add_prediction_arguments(parser)
    args = parser.parse_args()
    best = Path(DEFAULT_ROOT) / "best.ckpt"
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
        origins=args.origins,
        smooth_correction=args.smooth_correction,
    )


if __name__ == "__main__":
    main()
