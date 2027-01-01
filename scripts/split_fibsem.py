"""Create disjoint training and validation views of a 4 nm FIB-SEM volume."""

import sys
from argparse import ArgumentParser
from pathlib import Path

import h5py

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voxeldit2.iso4nm.datasets import raw_spacing
from voxeldit2.iso4nm.transforms import FINE

SOURCES = {
    "jrc_mus-cortex-3": ("jrc_mus-cortex-3.h5", (5910, 6395, 6351)),
    "jrc_fly-fsb-1": ("jrc_fly-fsb-1_center_6144.h5", (6144, 6144, 6144)),
}


def split_fibsem(folder):
    filename, shape = SOURCES[folder.name]
    path = folder / filename
    with h5py.File(path, "r") as f:
        main = f["main"]
        raw_spacing(main, FINE)
        if main.shape != shape:
            raise ValueError(f"Unexpected {filename} shape: {main.shape}")
        source = h5py.VirtualSource(filename, "/main", shape=main.shape)
        z, y, x = main.attrs.get("origin_zyx_nm", (0, 0, 0))
        # Leave more than one 480³ crop between training and held-out tissue.
        for name, start, stop in (("train", 0, 4608), ("val", 5120, main.shape[0])):
            layout = h5py.VirtualLayout((stop - start, *main.shape[1:]), dtype=main.dtype)
            layout[:] = source[start:stop, :, :]
            with h5py.File(folder / f"{name}.h5", "x") as out:
                view = out.create_virtual_dataset("main", layout)
                view.attrs.update(main.attrs)
                view.attrs["source_z_range"] = (start, stop)
                view.attrs["origin_zyx_nm"] = (z + start * FINE[0], y, x)
                if "cropped_region_offset_zyx" in main.attrs:
                    offset = main.attrs["cropped_region_offset_zyx"]
                    view.attrs["cropped_region_offset_zyx"] = offset + (start, 0, 0)
                    view.attrs["cropped_region_shape_zyx"] = view.shape


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("acquisition", choices=SOURCES, nargs="?", default="jrc_mus-cortex-3")
    split_fibsem(Path("data/FIB-SEM") / parser.parse_args().acquisition)
