"""Create two portable HDF5 views of the 4 nm cortex without duplicating voxels."""

from pathlib import Path

import h5py

from voxeldit2.iso4nm.datasets import raw_spacing
from voxeldit2.iso4nm.transforms import FINE


def split_cortex(path):
    with h5py.File(path, "r") as f:
        main = f["main"]
        raw_spacing(main, FINE)
        if main.shape != (5910, 6395, 6351):
            raise ValueError(f"Unexpected jrc_mus-cortex-3 shape: {main.shape}")
        source = h5py.VirtualSource(path.name, "/main", shape=main.shape)
        # Leave more than one 480³ crop between training and held-out tissue.
        for name, start, stop in (("train", 0, 4608), ("val", 5120, main.shape[0])):
            layout = h5py.VirtualLayout((stop - start, *main.shape[1:]), dtype=main.dtype)
            layout[:] = source[start:stop, :, :]
            with h5py.File(path.with_name(f"{name}.h5"), "x") as out:
                view = out.create_virtual_dataset("main", layout)
                view.attrs.update(main.attrs)
                view.attrs["source_z_range"] = (start, stop)
                view.attrs["origin_zyx_nm"] = (start * FINE[0], 0, 0)


if __name__ == "__main__":
    split_cortex(Path("data/FIB-SEM/jrc_mus-cortex-3/jrc_mus-cortex-3.h5"))
