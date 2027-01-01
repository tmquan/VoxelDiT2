"""Store joint targets for eligible labeled volumes.

Training then crops them like the EM instead of running distance transforms per step.
Large volumes and training images with a Z holdout keep their targets on the fly.

    python scripts/precompute_targets.py -c configs/iso4nm_joint_scratch.yaml
"""

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxeldit2.iso4nm.datasets import Crops  # noqa: E402
from voxeldit2.iso4nm.datasets.targets import (  # noqa: E402
    stored_targets,
    target_file,
    write_target_file,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--device", help="override data.gpu_targets (e.g. cpu or cuda:0)")
    parser.add_argument("--max-voxels", type=float, default=1e9, help="skip larger volumes")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    data = dict(cfg["data"], crop=cfg["model"]["crop"], seed=cfg.get("seed_everything", 0))
    if not data.get("label_pairs"):
        raise SystemExit("No label pairs configured; set data.label_pairs")
    cache = data.pop("target_cache", None)
    if not cache:
        raise SystemExit("Set data.target_cache in the config first")
    if args.device is None:
        args.device = "cuda:0" if data.get("gpu_targets") and torch.cuda.is_available() else "cpu"
    root = Path(data["data_root"]).expanduser()
    volumes = {}
    for training in (True, False):
        crops = Crops(data, training)
        for _, spec, files in crops.groups:
            if training and spec.get("exclude_z"):
                continue
            for path in files:
                entry = crops.manifest[str(path.relative_to(root))]
                if "label" in entry:
                    volumes[entry["label"]["path"]] = entry
    for label, entry in sorted(volumes.items()):
        spacing, zero = entry["spacing"], entry["label"]["zero_is_background"]
        voxels = math.prod(entry["shape"])
        if voxels > args.max_voxels:
            print(f"skipped  {label}: {voxels / 1e9:.1f} G voxels, targets stay on the fly")
            continue
        try:
            if stored_targets(cache, root, label, entry["shape"], spacing, zero) is not None:
                print(f"current  {label}")
                continue
        except ValueError:
            pass  # stale: compute it again
        start = time.perf_counter()
        path = write_target_file(
            root / label, target_file(cache, label), spacing, zero, device=args.device
        )
        size = path.stat().st_size / 2**20
        print(f"written  {label} -> {path} ({size:.0f} MiB, {time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
