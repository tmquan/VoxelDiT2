"""Continued pretraining: python -m voxeldit2.train or torchrun -m voxeldit2.train."""

import argparse
import math
import os

import h5py
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from .iso4nm.datasets import Crops
from .iso4nm.models import VoxelDiT2, head_width, load_pixeldit2, validate_crop
from .iso4nm.modules import train


def load_config(path, overrides):
    explicit_scratch = False
    for item in overrides:
        key, _, value = item.partition("=")
        if not key.strip() or value.strip() in ("", "~"):
            raise ValueError(f"Expected key=value, got {item!r}. Use init=null for scratch.")
        if key == "init":
            explicit_scratch = value == "null"
    config = OmegaConf.load(path)
    config.setdefault("num_sanity_val_steps", 2)
    config.setdefault("val_diffusion_steps", 1)
    config.setdefault("rotation_every", 4)
    config.setdefault("rotation_weight", 0.01)
    config.setdefault("section_dropout", 0.1)
    OmegaConf.set_struct(config, True)
    cli = OmegaConf.from_dotlist(overrides)
    cfg = OmegaConf.to_container(OmegaConf.merge(config, cli), resolve=True)
    # YAML treats a comment-only value such as init=#weights.ckpt as null.
    if "init" in cli and cfg["init"] is None and not explicit_scratch:
        raise ValueError("Expected a checkpoint path or explicit init=null for scratch training")
    for key in (
        "crop",
        "steps",
        "batch_size",
        "log_every",
        "eval_every",
        "num_sanity_val_steps",
        "val_diffusion_steps",
        "rotation_every",
        "save_every",
        "workers",
        "warmup",
        "seed",
    ):
        minimum = 0 if key in ("workers", "warmup", "seed", "num_sanity_val_steps") else 1
        if type(cfg[key]) is not int or cfg[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if type(cfg["lr"]) not in (float, int) or not math.isfinite(cfg["lr"]) or cfg["lr"] <= 0:
        raise ValueError("lr must be a finite positive number")
    for key in ("section_dropout", "rotation_weight"):
        if type(cfg[key]) not in (float, int) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    if cfg["section_dropout"] > 1:
        raise ValueError("section_dropout must be a probability in [0, 1]")
    for key in ("data_root", "output", "init"):
        if key == "init" and cfg[key] is None:
            continue
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"{key} must be a nonempty path")
    model = cfg["model"]
    for key in ("patch", "width", "depth", "heads"):
        if type(model[key]) is not int or model[key] < 1:
            raise ValueError(f"model.{key} must be a positive integer")
    for key in ("ar", "checkpointing"):
        if type(model[key]) is not bool:
            raise ValueError(f"model.{key} must be true or false")
    head_width(model["width"], model["heads"])
    validate_crop(cfg["crop"], model["patch"], model["ar"])
    return cfg


def check_inputs(cfg):
    """Check the actual configured files, without allocating model weights or writing a run."""
    with torch.device("meta"):
        model = VoxelDiT2(**cfg["model"])
    if cfg["init"] is None:
        print("Initialization: scratch")
    else:
        print(f"Local initializer: {load_pixeldit2(model, cfg['init'])}")
    for training in (True, False):
        data = Crops(cfg, training, with_mask=True)
        print(f"{'Training' if training else 'Validation'}: {len(data.manifest)} volumes")
        data.check_crops()
        for name, entry in data.manifest.items():
            z, y, x = (n // 2 for n in entry["shape"])
            with h5py.File(data.root / name, "r") as f:
                sample = f["main"][
                    max(0, z - 1) : z + 1, max(0, y - 128) : y + 128, max(0, x - 128) : x + 128
                ]
            lo, hi = entry["bounds"]
            clipped = np.count_nonzero((sample < lo) | (sample > hi))
            print(
                f"  {name}: {entry['spacing']} nm, range {lo:g}–{hi:g}, "
                f"center sample clipped {clipped}/{sample.size}"
            )
    print(f"CUDA devices: {torch.cuda.device_count()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iso4nm_cpt.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <output>/last.pt (default: outputs/cpt/last.pt). "
        "Start a new run only if the output directory is missing or empty.",
    )
    mode.add_argument(
        "--check", action="store_true", help="Verify local weights and data, then exit"
    )
    parser.add_argument("overrides", metavar="key=value", nargs="*")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.check:
        check_inputs(cfg)
        return
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(cfg, device, rank, world, args.resume)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
